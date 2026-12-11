"""Real-time terminal telemetry, UTF-8 console setup, report rendering, CSV/JSONL traces, and expert review export."""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

from pharma_agent.clients.llm import LLMCallResponse
from pharma_agent.context_manager import ContextSnapshot
from pharma_agent.models import (
    AgentRunResult,
    CategoryStatus,
    MedicalFinding,
    MultiLevelVerificationReport,
    ToolCallLog,
)

STATUS_LABELS_RU: dict[CategoryStatus, str] = {
    "detected": "Выявлено",
    "not_detected": "Не выявлено",
    "insufficient_data": "Недостаточно данных",
    "not_investigated": "Не исследовано",
    "source_unavailable": "Источник недоступен",
}

SIGNIFICANCE_LABELS_RU: dict[str, str] = {
    "high": "высокая",
    "moderate": "средняя",
    "low": "низкая",
    "undetermined": "неопределённая",
}


def configure_utf8_stdio() -> None:
    """Ensure clean UTF-8 output in Windows PowerShell and redirected stdout/stderr files."""
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


class TerminalObserver:
    """Streams real-time multi-stage agent telemetry to console."""

    def __init__(self, stream: TextIO | None = None) -> None:
        self._out = stream or sys.stdout

    def on_start(self, run_id: str, scenario_id: str, model_id: str, max_iterations: int) -> None:
        self._out.write(
            f"\n=== [Run {run_id}] Сценарий: {scenario_id} | Модель: {model_id} | Лимит итераций этапа сбора: {max_iterations} ===\n"
        )
        self._out.flush()

    def on_stage_start(self, stage_name: str, description: str) -> None:
        self._out.write(f"\n--- {description} ({stage_name}) ---\n")
        self._out.flush()

    def on_llm_step(
        self,
        stage: str,
        iteration: int,
        max_iterations: int,
        resp: LLMCallResponse,
        ctx: ContextSnapshot | None,
    ) -> None:
        speed_str = f"{resp.tokens_per_sec:.1f} tok/s" if resp.tokens_per_sec is not None else "н/д"
        ctx_str = (
            f" | Контекст: {ctx.tokens_used}/{ctx.context_limit} ({ctx.utilization_ratio * 100:.1f}%)"
            if ctx is not None
            else ""
        )
        r_str = f" | Reasoning: {resp.reasoning_tokens}" if resp.reasoning_tokens is not None else ""
        c_str = f" | Cached: {resp.cached_tokens}" if resp.cached_tokens is not None else ""
        fr_str = f" | finish={resp.finish_reason}" if resp.finish_reason else ""
        self._out.write(
            f"[{stage} {iteration}/{max_iterations}] Модель: {resp.latency_sec:.2f}s | "
            f"Токены вх/вых: {resp.prompt_tokens}/{resp.completion_tokens}{r_str}{c_str} | "
            f"Скорость: {speed_str}{fr_str}{ctx_str}\n"
        )
        self._out.flush()

    def on_tool_result(self, log: ToolCallLog) -> None:
        args_str = json.dumps(log.arguments, ensure_ascii=False)
        docs_str = ", ".join(log.found_documents) if log.found_documents else "нет"
        flags: list[str] = []
        if log.cache_hit:
            flags.append("cache_hit")
        if log.is_repeat_call:
            flags.append("repeat")
        flag_str = f" [{', '.join(flags)}]" if flags else ""
        err_part = f" | Ошибка: {log.error_message}" if log.error_message else ""
        self._out.write(
            f"  -> {log.tool_name}({args_str}) | Статус: {log.status}{flag_str} | "
            f"{log.tool_latency_ms:.1f} ms | {log.response_chars} chars | Документы: {docs_str}{err_part}\n"
        )
        self._out.flush()

    def on_verification(self, report: MultiLevelVerificationReport) -> None:
        self._out.write(f"\n[Верификация 5 уровней] Итоговый статус: {report.overall_status}\n")
        for lv in (
            report.level_1_structural,
            report.level_2_sources,
            report.level_3_quotes,
            report.level_4_medical_relevance,
            report.level_5_patient_consistency,
        ):
            self._out.write(f"  Уровень {lv.level} ({lv.name}): {lv.status.upper()}\n")
        self._out.flush()


def _format_finding_group(title: str, items: list[MedicalFinding], status: CategoryStatus) -> list[str]:
    status_ru = STATUS_LABELS_RU.get(status, status)
    lines = [f"\n{title} [Статус категории: {status_ru}]:"]
    if not items:
        lines.append(f"  - Записей нет ({status_ru}).")
        return lines

    for idx, item in enumerate(items, start=1):
        sig_ru = SIGNIFICANCE_LABELS_RU.get(item.clinical_significance, item.clinical_significance)
        lines.append(f"  {idx}. {item.title} [Значимость: {sig_ru} | Достаточность: {item.evidence_sufficiency}]")
        lines.append(f"     Препараты/вещества: {', '.join(item.related_drugs_or_substances)}")
        lines.append(f"     Описание: {item.description}")
        lines.append(f"     Обоснование: {item.rationale}")
        lines.append(f"     Возможные последствия: {item.potential_consequences}")
        lines.append(f"     Данные пациента: {', '.join(item.applicable_patient_data)}")
        if item.contraindication_condition_from_label or item.confirmed_patient_condition:
            lines.append(
                f"     Условие документа: {item.contraindication_condition_from_label} | "
                f"Подтверждённое состояние пациента: {item.confirmed_patient_condition}"
            )
        for ev in item.supporting_evidence:
            lines.append(
                f'     Доказательство [{ev.evidence_id or ev.source_id}] ({ev.source_type} {ev.source_id}, {ev.section_name}): "{ev.quote}" | {ev.url}'
            )
    return lines


def format_run_report(result: AgentRunResult) -> str:
    """Format full v2.0 clinical report, 5-level verification, and telemetry summary."""
    lines: list[str] = ["\n" + "=" * 78]
    lines.append(f"ИТОГОВОЕ ЗАКЛЮЧЕНИЕ СППВР v{result.harness_version} (Run: {result.run_id} | Сценарий: {result.scenario_id})")
    lines.append("=" * 78)

    if result.error_message and result.conclusion is None:
        lines.append(f"Статус выполнения: ОШИБКА ({result.error_message})")
    elif result.conclusion is not None:
        c = result.conclusion
        sig_ru = SIGNIFICANCE_LABELS_RU.get(c.overall_clinical_significance, c.overall_clinical_significance)
        lines.append(f"Общая клиническая значимость: {sig_ru}")
        lines.append(f"Недостаточность доказательств: {'ДА' if c.insufficient_evidence else 'НЕТ'}")
        lines.append(f"\nОбобщённое обоснование:\n  {c.summary_rationale}")

        st = c.category_statuses
        lines.extend(_format_finding_group("1. Лекарственные взаимодействия", c.drug_interactions, st.drug_interactions))
        lines.extend(_format_finding_group("2. Абсолютные противопоказания", c.absolute_contraindications, st.absolute_contraindications))
        lines.extend(_format_finding_group("3. Относительные противопоказания", c.relative_contraindications, st.relative_contraindications))
        lines.extend(_format_finding_group("4. Индивидуальные факторы риска", c.individual_risk_factors, st.individual_risk_factors))
        lines.extend(_format_finding_group("5. Аллергические риски", c.allergy_risks, st.allergy_risks))
        lines.extend(_format_finding_group("6. Дублирование действующих веществ", c.ingredient_duplications, st.ingredient_duplications))
        lines.extend(_format_finding_group("7. Недостаточность данных", c.data_insufficiencies, st.data_insufficiencies))

        if c.unexplored_questions:
            lines.append("\nНеисследованные вопросы:")
            for q in c.unexplored_questions:
                lines.append(f"  - {q}")

        lines.append("\nИсточники:")
        if c.sources:
            for s in c.sources:
                lines.append(f"  - [{s.source_type}] {s.source_id} | {s.title} | {s.url}")
        else:
            lines.append("  - Источники не указаны.")

        lines.append("\nОграничения анализа:")
        for lim in c.limitations:
            lines.append(f"  - {lim}")
        lines.append(f"\nПримечание: {c.disclaimer}")

    if result.verification is not None:
        v = result.verification
        lines.append("\n" + "-" * 78)
        lines.append(f"МНОГОУРОВНЕВАЯ ВЕРИФИКАЦИЯ (итоговый статус: {v.overall_status}):")
        for lv in (
            v.level_1_structural,
            v.level_2_sources,
            v.level_3_quotes,
            v.level_4_medical_relevance,
            v.level_5_patient_consistency,
        ):
            lines.append(f"  Уровень {lv.level} ({lv.name}): {lv.status.upper()} — {'; '.join(lv.details[:2])}")
        if v.critic_review is not None:
            lines.append(f"  Примечание критика: {v.critic_review.not_independent_medical_expertise_notice}")
        for w in v.warnings:
            lines.append(f"  [!] {w}")

    avg_speed = f"{result.avg_tokens_per_sec:.1f} tok/s" if result.avg_tokens_per_sec is not None else "н/д"
    r_tok = str(result.total_reasoning_tokens) if result.total_reasoning_tokens is not None else "null"
    c_tok = str(result.total_cached_tokens) if result.total_cached_tokens is not None else "null"
    lines.append("\n" + "-" * 78)
    lines.append("СУММАРНАЯ ТЕЛЕМЕТРИЯ:")
    lines.append(f"  Модель: {result.model_id} | Итоговый статус: {result.status}")
    lines.append(
        f"  Этапы (s): plan={result.stage_timings.planning_sec:.2f}, "
        f"evidence={result.stage_timings.evidence_collection_sec:.2f}, "
        f"synth={result.stage_timings.synthesis_sec:.2f}, "
        f"verify={result.stage_timings.verification_and_critic_sec:.2f} | "
        f"Всего: {result.total_elapsed_sec:.2f}s"
    )
    lines.append(
        f"  Инструменты: всего={result.total_tool_calls}, уникальных={result.unique_tool_calls}, "
        f"повторов={result.duplicate_tool_calls}, кэш={result.cached_tool_calls} | "
        f"Документов={result.documents_fetched_count}, фрагментов={result.evidence_snippets_count}"
    )
    lines.append(
        f"  Токены: in={result.total_prompt_tokens}, out={result.total_completion_tokens}, "
        f"total={result.total_tokens}, reasoning={r_tok}, cached={c_tok} | "
        f"Скорость: {avg_speed}"
    )
    lines.append(
        f"  Макс. контекст: {result.max_context_tokens} ({result.max_context_utilization_ratio * 100:.1f}%) | "
        f"JSON repairs={result.json_repair_attempts}, Critic revisions={result.critic_revisions_count}, Ошибки={result.errors_count}"
    )
    lines.append("=" * 78)
    return "\n".join(lines)


CSV_FIELDNAMES = [
    "run_id",
    "harness_version",
    "scenario_id",
    "timestamp_utc",
    "model",
    "status",
    "verification_status",
    "l1_structural",
    "l2_sources",
    "l3_quotes",
    "l4_relevance",
    "l5_patient_consistency",
    "iterations",
    "tool_calls",
    "unique_tool_calls",
    "duplicate_tool_calls",
    "cached_tool_calls",
    "documents_fetched",
    "evidence_snippets",
    "json_repairs",
    "critic_revisions",
    "contradictions_detected",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "reasoning_tokens",
    "cached_tokens",
    "max_context_tokens",
    "max_context_utilization_pct",
    "avg_tokens_per_sec",
    "analysis_time_sec",
    "errors_count",
    "verified_sources_count",
    "verified_quotes_count",
    "missing_quotes_count",
    "wrong_doc_attributions_count",
]


def write_results_csv(results: list[AgentRunResult], csv_path: Path, append: bool = False) -> Path:
    """Persist compact experiment telemetry to CSV without patient medical data."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = csv_path.is_file() and csv_path.stat().st_size > 0
    mode = "a" if append and file_exists else "w"
    write_header = not (append and file_exists)

    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with csv_path.open(mode, newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDNAMES)
        if write_header:
            writer.writeheader()
        for r in results:
            v = r.verification
            writer.writerow(
                {
                    "run_id": r.run_id,
                    "harness_version": r.harness_version,
                    "scenario_id": r.scenario_id,
                    "timestamp_utc": now_iso,
                    "model": r.model_id,
                    "status": r.status,
                    "verification_status": v.overall_status if v else "none",
                    "l1_structural": v.level_1_structural.status if v else "skipped",
                    "l2_sources": v.level_2_sources.status if v else "skipped",
                    "l3_quotes": v.level_3_quotes.status if v else "skipped",
                    "l4_relevance": v.level_4_medical_relevance.status if v else "skipped",
                    "l5_patient_consistency": v.level_5_patient_consistency.status if v else "skipped",
                    "iterations": r.iterations_completed,
                    "tool_calls": r.total_tool_calls,
                    "unique_tool_calls": r.unique_tool_calls,
                    "duplicate_tool_calls": r.duplicate_tool_calls,
                    "cached_tool_calls": r.cached_tool_calls,
                    "documents_fetched": r.documents_fetched_count,
                    "evidence_snippets": r.evidence_snippets_count,
                    "json_repairs": r.json_repair_attempts,
                    "critic_revisions": r.critic_revisions_count,
                    "contradictions_detected": r.contradictions_detected_count,
                    "input_tokens": r.total_prompt_tokens,
                    "output_tokens": r.total_completion_tokens,
                    "total_tokens": r.total_tokens,
                    "reasoning_tokens": r.total_reasoning_tokens if r.total_reasoning_tokens is not None else "",
                    "cached_tokens": r.total_cached_tokens if r.total_cached_tokens is not None else "",
                    "max_context_tokens": r.max_context_tokens,
                    "max_context_utilization_pct": f"{r.max_context_utilization_ratio * 100:.2f}",
                    "avg_tokens_per_sec": f"{r.avg_tokens_per_sec:.2f}" if r.avg_tokens_per_sec is not None else "",
                    "analysis_time_sec": f"{r.total_elapsed_sec:.3f}",
                    "errors_count": r.errors_count,
                    "verified_sources_count": len(v.verified_source_ids) if v else 0,
                    "verified_quotes_count": v.verified_quotes_count if v else 0,
                    "missing_quotes_count": len(v.missing_quotes) if v else 0,
                    "wrong_doc_attributions_count": len(v.wrong_document_attributions) if v else 0,
                }
            )
    return csv_path


def write_run_trace_jsonl(results: list[AgentRunResult], trace_path: Path, synthetic_only: bool = True) -> Path:
    """Write detailed per-step trace and raw model responses to JSONL (never logs secrets)."""
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with trace_path.open("w", encoding="utf-8") as fh:
        for res in results:
            payload: dict[str, Any] = res.model_dump()
            payload["synthetic_scenario_data"] = synthetic_only
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return trace_path


def export_expert_review_bundle(results: list[AgentRunResult], export_path: Path) -> Path:
    """Export conclusions and 5-level verification details for manual medical expert review."""
    export_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "disclaimer": "Синтетические исследовательские сценарии. Экспорт для ручной экспертной оценки.",
        "items": [
            {
                "run_id": r.run_id,
                "scenario_id": r.scenario_id,
                "model_id": r.model_id,
                "status": r.status,
                "conclusion": r.conclusion.model_dump() if r.conclusion else None,
                "verification": r.verification.model_dump() if r.verification else None,
                "manual_expert_annotation": {
                    "medical_accuracy_score_1_to_5": None,
                    "notes": "",
                },
            }
            for r in results
        ],
    }
    export_path.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
    return export_path
