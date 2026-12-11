"""Tests for all 10 scenarios, benchmark Precision/Recall/F1 metrics, CLI, and CSV/JSONL traces."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from pharma_agent.agent import PharmaAgentHarness
from pharma_agent.benchmark import evaluate_benchmark_runs
from pharma_agent.cli import cmd_analyze, cmd_benchmark, cmd_doctor, discover_scenario_files, load_patient_case
from pharma_agent.clients.llm import LLMClient
from pharma_agent.config import AppConfig
from pharma_agent.context_manager import ContextManager
from pharma_agent.models import AgentRunResult, MultiLevelVerificationReport, VerificationLevelResult
from pharma_agent.reporting import CSV_FIELDNAMES, export_expert_review_bundle, write_results_csv, write_run_trace_jsonl
from tests.test_agent_harness import (
    FakeOpenAISDK,
    WARFARIN_ID,
    _approved_critic_json,
    _mock_medical_clients,
    _plan_json,
    _valid_conclusion_json,
)


def test_all_10_scenarios_and_structured_references_valid():
    scenarios_dir = Path("scenarios")
    files = discover_scenario_files(scenarios_dir)
    assert len(files) >= 10

    refs = json.loads((scenarios_dir / "reference_expectations.json").read_text(encoding="utf-8"))
    seen_ids = set()
    for f in files:
        sid, case = load_patient_case(f)
        seen_ids.add(sid)
        assert sid in refs, f"Missing reference expectation for scenario '{sid}'"
        assert case.patient is not None

    expected_types = {
        "interaction",
        "multi_interaction",
        "contraindication",
        "allergy_risk",
        "duplicate_ingredient",
        "no_confirmed_interaction",
        "insufficient_data",
        "unknown_drug",
        "api_unavailable",
        "conflicting_evidence",
    }
    assert expected_types.issubset(seen_ids)


def test_csv_jsonl_and_expert_review_exports(tmp_path: Path):
    vrep = MultiLevelVerificationReport(
        overall_status="verified",
        level_1_structural=VerificationLevelResult(level=1, name="Структура", status="passed"),
        level_2_sources=VerificationLevelResult(level=2, name="Источники", status="passed"),
        level_3_quotes=VerificationLevelResult(level=3, name="Цитаты", status="passed"),
        level_4_medical_relevance=VerificationLevelResult(level=4, name="Релевантность", status="passed"),
        level_5_patient_consistency=VerificationLevelResult(level=5, name="Пациент", status="passed"),
        verified_source_ids=[WARFARIN_ID],
        verified_quotes_count=1,
    )
    res = AgentRunResult(
        run_id="20261210T120000Z_abc123",
        scenario_id="interaction",
        model_id="google_medgemma-2-4b-it-UD-Q4_K_XL",
        status="completed",
        verification=vrep,
        iterations_completed=2,
        total_tool_calls=2,
        unique_tool_calls=2,
        total_prompt_tokens=500,
        total_completion_tokens=150,
        total_tokens=650,
        total_reasoning_tokens=None,
        avg_tokens_per_sec=150.2,
        total_elapsed_sec=2.1,
    )
    csv_file = tmp_path / "exp.csv"
    write_results_csv([res], csv_file)

    with csv_file.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == CSV_FIELDNAMES
        rows = list(reader)
        assert len(rows) == 1
        assert rows[0]["reasoning_tokens"] == ""
        assert rows[0]["verification_status"] == "verified"

    raw_csv = csv_file.read_text(encoding="utf-8").lower()
    for forbidden in ("allerg", "chronic", "warfarin", "ibuprofen"):
        assert forbidden not in raw_csv

    trace_file = tmp_path / "trace.jsonl"
    write_run_trace_jsonl([res], trace_file)
    assert trace_file.is_file()

    review_file = tmp_path / "review.json"
    export_expert_review_bundle([res], review_file)
    bundle = json.loads(review_file.read_text(encoding="utf-8"))
    assert len(bundle["items"]) == 1


def test_benchmark_evaluation_precision_recall_f1_and_cli(tmp_path: Path):
    # Run one real-shaped interaction scenario through mocked harness and verify Precision/Recall/F1
    script = [
        {"content": _plan_json(), "timings": {"predicted_per_second": 152.0}},
        {"tool_calls": [{"id": "c1", "name": "get_label_section", "arguments": f'{{"id": "{WARFARIN_ID}", "section": "drug_interactions"}}'}]},
        {"content": "Готово."},
        {"content": _valid_conclusion_json(), "timings": {"predicted_per_second": 154.0}},
        {"content": _approved_critic_json()},
    ]
    cfg = AppConfig(results_dir=str(tmp_path / "results"))
    dm, pm = _mock_medical_clients()
    cm = ContextManager(cfg, enable_server_tokenize=False)
    harness = PharmaAgentHarness(
        cfg,
        llm_client=LLMClient(cfg, sdk_client=FakeOpenAISDK(script)),
        dailymed_client=dm,
        pubmed_client=pm,
        context_manager=cm,
    )

    rc = cmd_analyze(
        cfg,
        Path("scenarios/interaction.json"),
        csv_path=tmp_path / "ana.csv",
        export_review_path=tmp_path / "rev.json",
        harness=harness,
    )
    assert rc == 0
    assert (tmp_path / "rev.json").is_file()

    # Benchmark evaluation check against reference expectations
    _, case = load_patient_case(Path("scenarios/interaction.json"))
    harness2 = PharmaAgentHarness(
        cfg,
        llm_client=LLMClient(cfg, sdk_client=FakeOpenAISDK(script)),
        dailymed_client=dm,
        pubmed_client=pm,
        context_manager=cm,
    )
    run_res = harness2.run_analysis(case, scenario_id="interaction")
    refs = json.loads(Path("scenarios/reference_expectations.json").read_text(encoding="utf-8"))
    eval_rep = evaluate_benchmark_runs([run_res], reference_expectations=refs)
    assert eval_rep.medical_quality.true_positives == 1
    assert eval_rep.medical_quality.false_positives == 0
    assert eval_rep.medical_quality.f1_score == 1.0
    assert eval_rep.medical_quality.contraindication_classification_accuracy == 1.0
    assert eval_rep.evidentiary.verified_quotes_ratio == 1.0

    # Doctor command check
    sdk_doc = FakeOpenAISDK([{"tool_calls": [{"id": "p1", "name": "search_drug", "arguments": '{"name": "warfarin"}'}]}])
    assert cmd_doctor(cfg, skip_external_api=False, llm_client=LLMClient(cfg, sdk_client=sdk_doc), dailymed_client=dm, pubmed_client=pm) == 0

    # Benchmark command across all 10 scenarios with mocks
    bench_steps = []
    for _ in range(10):
        bench_steps.extend(
            [
                {"content": _plan_json()},
                {"content": "Сбор завершён."},
                {"content": _valid_conclusion_json(insufficient=True, include_finding=False)},
                {"content": _approved_critic_json()},
            ]
        )
    bench_harness = PharmaAgentHarness(
        cfg,
        llm_client=LLMClient(cfg, sdk_client=FakeOpenAISDK(bench_steps)),
        dailymed_client=dm,
        pubmed_client=pm,
        context_manager=cm,
    )
    bench_csv = tmp_path / "bench.csv"
    rc_bench = cmd_benchmark(cfg, Path("scenarios"), bench_csv, runs_per_scenario=1, harness=bench_harness)
    assert rc_bench == 0
    assert bench_csv.is_file()

    dm.close()
    pm.close()
    cm.close()
