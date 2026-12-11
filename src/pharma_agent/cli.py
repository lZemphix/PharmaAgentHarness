"""CLI interface for pharma_agent v2.0: doctor, analyze, and benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from pharma_agent.agent import PharmaAgentHarness
from pharma_agent.benchmark import evaluate_benchmark_runs, format_benchmark_summary, save_benchmark_summary_json
from pharma_agent.clients.dailymed import DailyMedClient, MedicalAPIError
from pharma_agent.clients.llm import LLMClient, LLMConnectionError
from pharma_agent.clients.pubmed import PubMedClient
from pharma_agent.config import AppConfig
from pharma_agent.models import AgentRunResult, PatientCaseInput
from pharma_agent.reporting import (
    TerminalObserver,
    configure_utf8_stdio,
    export_expert_review_bundle,
    format_run_report,
    write_results_csv,
    write_run_trace_jsonl,
)
from pharma_agent.tools import OPENAI_TOOLS


def load_patient_case(path: Path) -> tuple[str, PatientCaseInput]:
    """Load and validate synthetic patient scenario JSON."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    case = PatientCaseInput.model_validate(raw)
    scenario_id = case.scenario_id or path.stem
    return scenario_id, case


def cmd_doctor(
    config: AppConfig,
    skip_external_api: bool = False,
    llm_client: LLMClient | None = None,
    dailymed_client: DailyMedClient | None = None,
    pubmed_client: PubMedClient | None = None,
) -> int:
    """Verify local llama-server connection, /v1/models discovery, Function Calling, and medical APIs."""
    print(f"[doctor] Проверка LLM сервера: {config.llm_base_url}")
    print(
        f"[doctor] Контекстное окно: {config.llm_context_size} "
        f"(резерв вывода={config.context_reserved_output_tokens}, запас={config.context_safety_margin_tokens})"
    )
    llm = llm_client or LLMClient(config)
    ok = True

    try:
        models = llm.list_models()
        model_id = llm.discover_model()
        print(f"  [OK] Доступные модели (/v1/models): {models}")
        print(f"  [OK] Выбранная модель: {model_id}")
    except LLMConnectionError as exc:
        print(f"  [FAIL] Ошибка подключения к модели: {exc}")
        return 1

    print("[doctor] Проверка OpenAI Function Calling...")
    try:
        probe_messages = [
            {
                "role": "system",
                "content": "You have a search_drug tool. Always call search_drug when asked to look up a drug.",
            },
            {
                "role": "user",
                "content": "Look up 'warfarin' using search_drug.",
            },
        ]
        resp = llm.chat_completion(
            messages=probe_messages,
            tools=[OPENAI_TOOLS[0]],
            tool_choice="auto",
            model_id=model_id,
        )
        if resp.tool_calls:
            tc = resp.tool_calls[0]
            speed = f"{resp.tokens_per_sec:.1f} tok/s" if resp.tokens_per_sec else "н/д"
            print(
                f"  [OK] Function Calling работает: {tc['name']}({tc['arguments']}) | "
                f"время: {resp.latency_sec:.2f}s | скорость: {speed}"
            )
        else:
            print(
                f"  [WARN] Модель ответила без вызова инструмента (finish_reason={resp.finish_reason}): "
                f"{(resp.content or '')[:120]}"
            )
            ok = False
    except LLMConnectionError as exc:
        print(f"  [FAIL] Ошибка проверки Function Calling: {exc}")
        ok = False

    if not skip_external_api:
        print("[doctor] Проверка официальных API DailyMed и NCBI PubMed...")
        dm = dailymed_client or DailyMedClient(timeout_sec=config.tool_http_timeout_sec)
        pm = pubmed_client or PubMedClient(
            tool=config.ncbi_tool,
            email=config.ncbi_email,
            api_key=config.ncbi_api_key,
            timeout_sec=config.tool_http_timeout_sec,
        )
        try:
            dm_res = dm.search_drug("warfarin", limit=1)
            print(f"  [OK] DailyMed API доступен (найдено записей: {dm_res['count']})")
        except MedicalAPIError as exc:
            print(f"  [FAIL] DailyMed API недоступен: {exc}")
            ok = False
        finally:
            if dailymed_client is None:
                dm.close()

        try:
            pm_res = pm.search_research("warfarin", limit=1)
            print(f"  [OK] NCBI PubMed E-utilities доступен (всего по запросу: {pm_res['total_count']})")
        except MedicalAPIError as exc:
            print(f"  [FAIL] NCBI PubMed API недоступен: {exc}")
            ok = False
        finally:
            if pubmed_client is None:
                pm.close()

    return 0 if ok else 1


def cmd_analyze(
    config: AppConfig,
    input_path: Path,
    csv_path: Path | None = None,
    trace_path: Path | None = None,
    export_review_path: Path | None = None,
    harness: PharmaAgentHarness | None = None,
) -> int:
    """Run 4-stage scenario analysis and print live telemetry, conclusion, and verification."""
    scenario_id, case = load_patient_case(input_path)
    agent = harness or PharmaAgentHarness(config=config, observer=TerminalObserver())
    result = agent.run_analysis(case, scenario_id=scenario_id)
    print(format_run_report(result))

    if csv_path is not None:
        out = write_results_csv([result], csv_path, append=True)
        print(f"Статистика сохранена в CSV: {out}")

    results_root = Path(config.results_dir)
    actual_trace = trace_path or (results_root / "traces" / f"{result.run_id}_{scenario_id}.jsonl")
    write_run_trace_jsonl([result], actual_trace, synthetic_only=True)
    print(f"Подробная трассировка сохранена: {actual_trace}")

    if export_review_path is not None:
        export_expert_review_bundle([result], export_review_path)
        print(f"Экспорт для экспертной оценки: {export_review_path}")

    return 0 if result.status in ("completed", "budget_exhausted_synthesized", "incomplete_verification", "limited_context") else 1


def discover_scenario_files(scenarios_dir: Path) -> list[Path]:
    """Return sorted scenario JSON files excluding reference expectations."""
    return [
        p
        for p in sorted(scenarios_dir.glob("*.json"))
        if p.name != "reference_expectations.json"
    ]


def cmd_benchmark(
    config: AppConfig,
    scenarios_dir: Path,
    csv_path: Path,
    runs_per_scenario: int = 1,
    trace_path: Path | None = None,
    export_review_path: Path | None = None,
    harness: PharmaAgentHarness | None = None,
) -> int:
    """Run all synthetic scenarios (with optional repetitions), compute 3 metric groups, and save CSV/JSONL."""
    files = discover_scenario_files(scenarios_dir)
    if not files:
        print(f"Сценарии не найдены в каталоге: {scenarios_dir}", file=sys.stderr)
        return 1

    batch_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    agent = harness or PharmaAgentHarness(config=config, observer=TerminalObserver())
    results: list[AgentRunResult] = []

    for rep in range(1, max(1, runs_per_scenario) + 1):
        for path in files:
            scenario_id, case = load_patient_case(path)
            res = agent.run_analysis(case, scenario_id=scenario_id)
            results.append(res)
            print(format_run_report(res))

    ref_path = scenarios_dir / "reference_expectations.json"
    refs = json.loads(ref_path.read_text(encoding="utf-8")) if ref_path.is_file() else {}
    cfg_snap = {
        "llm_base_url": config.llm_base_url,
        "llm_context_size": config.llm_context_size,
        "llm_temperature": config.llm_temperature,
        "llm_seed": config.llm_seed,
        "medical_api_mode": config.medical_api_mode,
        "runs_per_scenario": runs_per_scenario,
    }
    eval_report = evaluate_benchmark_runs(results, reference_expectations=refs, config_snapshot=cfg_snap)
    print(format_benchmark_summary(eval_report))

    # Never overwrite prior benchmark runs unless user explicitly specified exact file path
    actual_csv = csv_path
    if csv_path == Path(config.benchmark_output_csv):
        actual_csv = csv_path.with_name(f"{csv_path.stem}_{batch_id}{csv_path.suffix}")
    out_csv = write_results_csv(results, actual_csv, append=False)

    results_root = Path(config.results_dir)
    actual_trace = trace_path or (results_root / "traces" / f"benchmark_{batch_id}.jsonl")
    write_run_trace_jsonl(results, actual_trace, synthetic_only=True)

    summary_json = results_root / f"benchmark_summary_{batch_id}.json"
    save_benchmark_summary_json(eval_report, summary_json)

    if export_review_path is not None:
        export_expert_review_bundle(results, export_review_path)
        print(f"Экспорт для экспертной оценки: {export_review_path}")

    print(f"\nБенчмарк завершён ({len(results)} запусков).")
    print(f"  CSV: {out_csv}")
    print(f"  JSONL трасса: {actual_trace}")
    print(f"  Сводка метрик: {summary_json}")
    has_fatal = any(r.status == "error" for r in results)
    return 1 if has_fatal else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pharma_agent",
        description="СППВР v2.1: многоэтапный агентный харнес анализа лекарственной терапии.",
    )
    parser.add_argument("--api-mode", choices=["live", "replay", "record"], default=None, help="Режим работы с DailyMed/PubMed API.")
    parser.add_argument("--reasoning", choices=["auto", "on", "off"], default=None, help="Глобальная настройка reasoning.")
    parser.add_argument("--seed", type=int, default=None, help="Seed генерации модели (если поддерживается сервером).")
    parser.add_argument("--json-schema", action="store_true", help="Включить grammar/json_schema в response_format.")
    parser.add_argument("--no-json-schema", action="store_true", help="Принудительно отключить grammar/json_schema в response_format.")

    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Диагностика подключения к локальной модели, Function Calling и медицинским API.")
    p_doc.add_argument("--skip-external-api", action="store_true", help="Не проверять внешние API DailyMed/PubMed.")

    p_ana = sub.add_parser("analyze", help="Анализ одного JSON-сценария пациента.")
    p_ana.add_argument("--input", "-i", required=True, type=Path, help="Путь к JSON-файлу сценария.")
    p_ana.add_argument("--csv", type=Path, default=None, help="Путь для дозаписи статистики в CSV.")
    p_ana.add_argument("--trace", type=Path, default=None, help="Путь для сохранения JSONL трассы.")
    p_ana.add_argument("--export-review", type=Path, default=None, help="Путь экспорта JSON для ручной экспертной проверки.")

    p_bench = sub.add_parser("benchmark", help="Запуск серии экспериментов по всем сценариям.")
    p_bench.add_argument("--dir", type=Path, default=Path("scenarios"), help="Каталог со сценариями (по умолчанию scenarios).")
    p_bench.add_argument("--csv", type=Path, default=None, help="Путь для сохранения CSV статистики.")
    p_bench.add_argument("--runs", type=int, default=1, help="Количество повторений каждого сценария.")
    p_bench.add_argument("--trace", type=Path, default=None, help="Путь для сохранения JSONL трассы.")
    p_bench.add_argument("--export-review", type=Path, default=None, help="Путь экспорта JSON для ручной экспертной проверки.")

    return parser


def main(argv: list[str] | None = None) -> int:
    configure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    config = AppConfig.from_env()

    if args.api_mode:
        config.medical_api_mode = args.api_mode
    if args.reasoning:
        config.reasoning_default = args.reasoning
    if args.seed is not None:
        config.llm_seed = args.seed
    if args.json_schema:
        config.llm_use_json_schema = True
    if args.no_json_schema:
        config.llm_use_json_schema = False

    if args.command == "doctor":
        return cmd_doctor(config, skip_external_api=args.skip_external_api)
    if args.command == "analyze":
        return cmd_analyze(
            config,
            input_path=args.input,
            csv_path=args.csv,
            trace_path=args.trace,
            export_review_path=args.export_review,
        )
    if args.command == "benchmark":
        csv_out = args.csv or Path(config.benchmark_output_csv)
        return cmd_benchmark(
            config,
            scenarios_dir=args.dir,
            csv_path=csv_out,
            runs_per_scenario=args.runs,
            trace_path=args.trace,
            export_review_path=args.export_review,
        )
    parser.print_help()
    return 2
