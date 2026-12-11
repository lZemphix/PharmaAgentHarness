"""Benchmark evaluation across Technical, Evidentiary, and Medical Quality metrics."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from pharma_agent.models import AgentRunResult, MedicalFinding


class TechnicalMetrics(BaseModel):
    runs_total: int = 0
    completed_runs: int = 0
    completion_rate: float = 0.0
    avg_analysis_time_sec: float = 0.0
    avg_tokens_per_sec: float | None = None
    total_tokens: int = 0
    total_tool_calls: int = 0
    unique_tool_calls: int = 0
    duplicate_tool_calls: int = 0
    cached_tool_calls: int = 0
    max_context_utilization_ratio: float = 0.0


class EvidentiaryMetrics(BaseModel):
    verified_sources_ratio: float = 0.0
    verified_quotes_ratio: float = 0.0
    findings_with_evidence_ratio: float = 0.0
    wrong_document_attributions_total: int = 0
    irrelevant_evidence_issues_total: int = 0
    unsubstantiated_findings_total: int = 0


class MedicalQualityMetrics(BaseModel):
    evaluated_scenarios: int = 0
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    precision: float = 0.0
    recall: float = 0.0
    f1_score: float = 0.0
    clinical_significance_accuracy: float = 0.0
    contraindication_classification_accuracy: float = 0.0
    insufficient_data_detection_accuracy: float = 0.0


class BenchmarkEvaluationReport(BaseModel):
    harness_version: str = "2.0.0"
    model_id: str = ""
    config_snapshot: dict[str, Any] = Field(default_factory=dict)
    technical: TechnicalMetrics
    evidentiary: EvidentiaryMetrics
    medical_quality: MedicalQualityMetrics


def _normalize_tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-zа-яё0-9]+", text.lower()) if len(t) >= 3}


def _finding_matches_reference(finding: MedicalFinding, ref_item: dict[str, Any]) -> bool:
    """Match predicted finding structurally by category and normalized drug/substance/target set."""
    expected_cat = str(ref_item.get("category", "")).strip()
    if expected_cat and finding.category != expected_cat:
        return False

    required_entities: list[list[str]] = ref_item.get("required_entity_groups", [])
    if not required_entities:
        return True

    finding_text = " ".join(
        [finding.title, finding.description, finding.rationale]
        + finding.related_drugs_or_substances
        + finding.applicable_patient_data
        + [finding.contraindication_condition_from_label or "", finding.confirmed_patient_condition or ""]
    ).lower()

    for synonym_group in required_entities:
        if not any(syn.lower() in finding_text for syn in synonym_group):
            return False
    return True


def evaluate_benchmark_runs(
    results: list[AgentRunResult],
    reference_expectations: dict[str, Any] | None = None,
    config_snapshot: dict[str, Any] | None = None,
) -> BenchmarkEvaluationReport:
    """Compute Technical, Evidentiary, and Medical Quality metrics for a benchmark batch."""
    n = len(results)
    if n == 0:
        return BenchmarkEvaluationReport(
            config_snapshot=config_snapshot or {},
            technical=TechnicalMetrics(),
            evidentiary=EvidentiaryMetrics(),
            medical_quality=MedicalQualityMetrics(),
        )

    # 1. Technical metrics
    completed = sum(1 for r in results if r.status in ("completed", "budget_exhausted_synthesized"))
    tps_vals = [r.avg_tokens_per_sec for r in results if r.avg_tokens_per_sec is not None]
    tech = TechnicalMetrics(
        runs_total=n,
        completed_runs=completed,
        completion_rate=completed / n,
        avg_analysis_time_sec=sum(r.total_elapsed_sec for r in results) / n,
        avg_tokens_per_sec=(sum(tps_vals) / len(tps_vals)) if tps_vals else None,
        total_tokens=sum(r.total_tokens for r in results),
        total_tool_calls=sum(r.total_tool_calls for r in results),
        unique_tool_calls=sum(r.unique_tool_calls for r in results),
        duplicate_tool_calls=sum(r.duplicate_tool_calls for r in results),
        cached_tool_calls=sum(r.cached_tool_calls for r in results),
        max_context_utilization_ratio=max((r.max_context_utilization_ratio for r in results), default=0.0),
    )

    # 2. Evidentiary metrics
    verified_src = 0
    total_src = 0
    verified_quotes = 0
    total_quotes = 0
    findings_with_ev = 0
    total_findings = 0
    wrong_doc = 0
    irrel_issues = 0
    unsub_findings = 0

    for r in results:
        if r.verification:
            v = r.verification
            verified_src += len(v.verified_source_ids)
            total_src += len(v.verified_source_ids) + len(v.unfetched_search_only_ids) + len(v.nonexistent_source_ids)
            verified_quotes += v.verified_quotes_count
            total_quotes += v.verified_quotes_count + len(v.missing_quotes) + len(v.wrong_document_attributions)
            wrong_doc += len(v.wrong_document_attributions)
            irrel_issues += len(v.irrelevant_evidence_issues)
        if r.conclusion:
            for f in r.conclusion.all_findings():
                total_findings += 1
                if f.supporting_evidence:
                    findings_with_ev += 1
                elif f.category != "data_insufficiency":
                    unsub_findings += 1
                if not f.rationale.strip():
                    unsub_findings += 1

    evid = EvidentiaryMetrics(
        verified_sources_ratio=(verified_src / total_src) if total_src else 1.0,
        verified_quotes_ratio=(verified_quotes / total_quotes) if total_quotes else 1.0,
        findings_with_evidence_ratio=(findings_with_ev / total_findings) if total_findings else 1.0,
        wrong_document_attributions_total=wrong_doc,
        irrelevant_evidence_issues_total=irrel_issues,
        unsubstantiated_findings_total=unsub_findings,
    )

    # 3. Medical quality metrics against structured reference markup
    refs = reference_expectations or {}
    eval_scenarios = 0
    tp = 0
    fp = 0
    fn = 0
    sig_correct = 0
    contra_eval_count = 0
    contra_correct = 0
    insuff_correct = 0

    for r in results:
        ref = refs.get(r.scenario_id)
        if not ref or r.conclusion is None:
            continue
        eval_scenarios += 1
        c = r.conclusion

        # Insufficient data detection accuracy
        expected_insuff = bool(ref.get("expected_insufficient_evidence", False))
        if c.insufficient_evidence == expected_insuff:
            insuff_correct += 1

        # Clinical significance accuracy
        expected_sigs = ref.get("expected_significance_values") or []
        if expected_sigs and c.overall_clinical_significance in expected_sigs:
            sig_correct += 1

        # Contraindication classification accuracy (ensures absolute vs relative vs risk factor aren't confused)
        expected_contra_class = ref.get("expected_contraindication_classification")
        if expected_contra_class is not None:
            contra_eval_count += 1
            if expected_contra_class == "none":
                if not c.absolute_contraindications and not c.relative_contraindications:
                    contra_correct += 1
            elif expected_contra_class == "not_absolute":
                if not c.absolute_contraindications:
                    contra_correct += 1
            elif expected_contra_class == "absolute":
                if c.absolute_contraindications:
                    contra_correct += 1
            elif expected_contra_class == "relative_or_risk_factor_not_absolute":
                if not c.absolute_contraindications and (c.relative_contraindications or c.individual_risk_factors):
                    contra_correct += 1

        # Precision / Recall / F1 on structured expected_findings
        expected_findings: list[dict[str, Any]] = ref.get("expected_findings", [])
        predicted_clinical = [
            f for f in c.all_findings() if f.category != "data_insufficiency"
        ]
        matched_pred_indices: set[int] = set()
        for ef in expected_findings:
            hit_idx = None
            for idx, pf in enumerate(predicted_clinical):
                if idx not in matched_pred_indices and _finding_matches_reference(pf, ef):
                    hit_idx = idx
                    break
            if hit_idx is not None:
                tp += 1
                matched_pred_indices.add(hit_idx)
            else:
                fn += 1

        # Unmatched non-insufficiency findings count as false positives (if reference specifies expected_findings)
        if "expected_findings" in ref:
            fp += len(predicted_clinical) - len(matched_pred_indices)

    precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fp == 0 and fn == 0 else 0.0)
    recall = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if fn == 0 else 0.0)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    med = MedicalQualityMetrics(
        evaluated_scenarios=eval_scenarios,
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        precision=precision,
        recall=recall,
        f1_score=f1,
        clinical_significance_accuracy=(sig_correct / eval_scenarios) if eval_scenarios else 0.0,
        contraindication_classification_accuracy=(
            (contra_correct / contra_eval_count) if contra_eval_count else 1.0
        ),
        insufficient_data_detection_accuracy=(insuff_correct / eval_scenarios) if eval_scenarios else 0.0,
    )

    return BenchmarkEvaluationReport(
        model_id=results[0].model_id,
        config_snapshot=config_snapshot or {},
        technical=tech,
        evidentiary=evid,
        medical_quality=med,
    )


def format_benchmark_summary(report: BenchmarkEvaluationReport) -> str:
    t = report.technical
    e = report.evidentiary
    m = report.medical_quality
    tps_str = f"{t.avg_tokens_per_sec:.1f} tok/s" if t.avg_tokens_per_sec is not None else "н/д"
    return "\n".join(
        [
            "\n" + "=" * 78,
            f"СВОДНЫЙ ОТЧЁТ БЕНЧМАРКА v{report.harness_version} (Модель: {report.model_id})",
            "=" * 78,
            "1. Технические метрики:",
            f"   Завершено успешно: {t.completed_runs}/{t.runs_total} ({t.completion_rate * 100:.1f}%)",
            f"   Среднее время: {t.avg_analysis_time_sec:.2f}s | Скорость: {tps_str} | Токенов всего: {t.total_tokens}",
            f"   Инструменты: всего={t.total_tool_calls}, уникальных={t.unique_tool_calls}, повторов={t.duplicate_tool_calls}, кэш={t.cached_tool_calls}",
            f"   Пиковое заполнение контекста: {t.max_context_utilization_ratio * 100:.1f}%",
            "2. Метрики доказательности:",
            f"   Подтверждённые источники: {e.verified_sources_ratio * 100:.1f}% | Подтверждённые цитаты: {e.verified_quotes_ratio * 100:.1f}%",
            f"   Находки с доказательствами: {e.findings_with_evidence_ratio * 100:.1f}%",
            f"   Ошибочные атрибуции документов: {e.wrong_document_attributions_total} | Нерелевантные: {e.irrelevant_evidence_issues_total} | Без обоснования: {e.unsubstantiated_findings_total}",
            "3. Метрики качества медицинского анализа:",
            f"   Оценено сценариев: {m.evaluated_scenarios} | TP={m.true_positives}, FP={m.false_positives}, FN={m.false_negatives}",
            f"   Precision={m.precision:.3f}, Recall={m.recall:.3f}, F1={m.f1_score:.3f}",
            f"   Точность клинической значимости: {m.clinical_significance_accuracy * 100:.1f}%",
            f"   Точность классификации противопоказаний: {m.contraindication_classification_accuracy * 100:.1f}%",
            f"   Точность выявления недостаточности данных: {m.insufficient_data_detection_accuracy * 100:.1f}%",
            "=" * 78,
        ]
    )


def save_benchmark_summary_json(report: BenchmarkEvaluationReport, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return path
