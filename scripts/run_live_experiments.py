"""Standalone script for running real v2.0 experiments against local llama.cpp (MedGemma 2 E4B / Qwen).

Usage:
    uv run python scripts/run_live_experiments.py
    uv run python scripts/run_live_experiments.py --runs 2 --api-mode record
    uv run python scripts/run_live_experiments.py --api-mode replay --export-review results/expert_review.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from pharma_agent.agent import PharmaAgentHarness
from pharma_agent.benchmark import evaluate_benchmark_runs, format_benchmark_summary, save_benchmark_summary_json
from pharma_agent.cli import discover_scenario_files, load_patient_case
from pharma_agent.clients.llm import LLMClient, LLMConnectionError
from pharma_agent.config import AppConfig
from pharma_agent.reporting import (
    TerminalObserver,
    configure_utf8_stdio,
    export_expert_review_bundle,
    format_run_report,
    write_results_csv,
    write_run_trace_jsonl,
)


def main() -> int:
    configure_utf8_stdio()
    parser = argparse.ArgumentParser(
        description="Запуск реальных экспериментов v2.1 с локальной моделью (MedGemma 2 E4B / Qwen)."
    )
    parser.add_argument("--scenarios", type=Path, default=Path("scenarios"))
    parser.add_argument("--runs", type=int, default=1, help="Количество повторений каждого сценария.")
    parser.add_argument("--api-mode", choices=["live", "replay", "record"], default=None)
    parser.add_argument("--reasoning", choices=["auto", "on", "off"], default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--json-schema", action="store_true")
    parser.add_argument("--no-json-schema", action="store_true")
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--export-review", type=Path, default=None)
    args = parser.parse_args()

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

    llm = LLMClient(config)
    try:
        model_id = llm.discover_model()
        print(f"Подключение к локальной модели подтверждено: {model_id} ({config.llm_base_url})")
    except LLMConnectionError as exc:
        print(
            f"[ERROR] Локальный сервер llama-server недоступен ({config.llm_base_url}): {exc}\n"
            "Запустите llama-server перед проведением реальных экспериментов.",
            file=sys.stderr,
        )
        return 1

    batch_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    ref_path = args.scenarios / "reference_expectations.json"
    references = json.loads(ref_path.read_text(encoding="utf-8")) if ref_path.is_file() else {}

    files = discover_scenario_files(args.scenarios)
    harness = PharmaAgentHarness(config=config, llm_client=llm, observer=TerminalObserver())
    results = []

    for _ in range(max(1, args.runs)):
        for path in files:
            scenario_id, case = load_patient_case(path)
            res = harness.run_analysis(case, scenario_id=scenario_id)
            results.append(res)
            print(format_run_report(res))

    cfg_snap = {
        "model_id": model_id,
        "llm_context_size": config.llm_context_size,
        "llm_temperature": config.llm_temperature,
        "llm_seed": config.llm_seed,
        "medical_api_mode": config.medical_api_mode,
        "runs_per_scenario": args.runs,
    }
    eval_report = evaluate_benchmark_runs(results, reference_expectations=references, config_snapshot=cfg_snap)
    print(format_benchmark_summary(eval_report))

    results_root = Path(config.results_dir)
    csv_out = args.csv or (results_root / f"live_experiments_{batch_id}.csv")
    write_results_csv(results, csv_out, append=False)
    trace_out = results_root / "traces" / f"live_experiments_{batch_id}.jsonl"
    write_run_trace_jsonl(results, trace_out, synthetic_only=True)
    summary_out = results_root / f"live_summary_{batch_id}.json"
    save_benchmark_summary_json(eval_report, summary_out)

    review_out = args.export_review or (results_root / f"expert_review_{batch_id}.json")
    export_expert_review_bundle(results, review_out)

    print(f"\nРеальные эксперименты завершены ({len(results)} запусков).")
    print(f"  CSV: {csv_out}")
    print(f"  JSONL трасса: {trace_out}")
    print(f"  Сводка метрик: {summary_out}")
    print(f"  Экспорт для экспертной оценки: {review_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
