"""End-to-end mocked tests for the v2.0 4-stage PharmaAgentHarness covering all edge/failure cases."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace
from typing import Any

import httpx

from pharma_agent.agent import PharmaAgentHarness
from pharma_agent.clients.dailymed import DailyMedClient
from pharma_agent.clients.llm import LLMClient
from pharma_agent.clients.pubmed import PubMedClient
from pharma_agent.config import AppConfig
from pharma_agent.context_manager import ContextManager
from pharma_agent.models import MedicationEntry, PatientCaseInput, PatientProfile
from tests.test_clients import SAMPLE_PUBMED_XML, SAMPLE_SPL_XML

WARFARIN_ID = "73b8e5ab-86f8-44f8-b290-346acb81c9ae"
WARFARIN_URL = f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={WARFARIN_ID}"


class FakeToolCall:
    def __init__(self, call_id: str, name: str, arguments: str) -> None:
        self.id = call_id
        self.function = SimpleNamespace(name=name, arguments=arguments)


class FakeOpenAISDK:
    """Scripted OpenAI-compatible SDK mock simulating MedGemma 2 E4B / Qwen via llama-server."""

    def __init__(
        self,
        scripted_steps: list[dict[str, Any]],
        model_id: str = "google_medgemma-2-4b-it-UD-Q4_K_XL",
    ) -> None:
        self._steps = list(scripted_steps)
        self._idx = 0
        self.captured_requests: list[dict[str, Any]] = []
        self.models = SimpleNamespace(list=lambda: SimpleNamespace(data=[SimpleNamespace(id=model_id)]))
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> Any:
        self.captured_requests.append(kwargs)
        step = self._steps[min(self._idx, len(self._steps) - 1)]
        self._idx += 1
        if step.get("sleep_sec"):
            time.sleep(step["sleep_sec"])

        tool_calls = [
            FakeToolCall(tc["id"], tc["name"], tc["arguments"])
            for tc in step.get("tool_calls", [])
        ]
        msg = SimpleNamespace(content=step.get("content", ""), tool_calls=tool_calls)
        choice = SimpleNamespace(message=msg, finish_reason="tool_calls" if tool_calls else "stop")
        usage_kwargs: dict[str, Any] = {
            "prompt_tokens": step.get("prompt_tokens", 120),
            "completion_tokens": step.get("completion_tokens", 45),
            "total_tokens": step.get("prompt_tokens", 120) + step.get("completion_tokens", 45),
        }
        if "reasoning_tokens" in step:
            usage_kwargs["completion_tokens_details"] = SimpleNamespace(reasoning_tokens=step["reasoning_tokens"])
        if "cached_tokens" in step:
            usage_kwargs["prompt_tokens_details"] = SimpleNamespace(cached_tokens=step["cached_tokens"])
        usage = SimpleNamespace(**usage_kwargs)
        timings = step.get("timings")
        extra = {"timings": timings} if timings is not None else {}
        return SimpleNamespace(choices=[choice], usage=usage, model_extra=extra)


def _mock_medical_clients(simulate_unavailable: bool = False):
    def dm_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/spls.json"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "setid": WARFARIN_ID,
                            "title": "WARFARIN SODIUM TABLET",
                            "published_date": "Nov 12, 2026",
                            "spl_version": 3,
                        }
                    ]
                },
            )
        if request.url.path.endswith(f"/{WARFARIN_ID}.xml"):
            return httpx.Response(200, text=SAMPLE_SPL_XML)
        return httpx.Response(404)

    def pm_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("esearch.fcgi"):
            return httpx.Response(200, json={"esearchresult": {"count": "1", "idlist": ["42194417"]}})
        if request.url.path.endswith("esummary.fcgi"):
            return httpx.Response(
                200,
                json={
                    "result": {
                        "42194417": {
                            "title": "Warfarin and ibuprofen bleeding risk",
                            "source": "Thromb Res",
                            "pubdate": "2025",
                            "pubtype": ["Systematic Review"],
                            "authors": [{"name": "Smith JA"}],
                        }
                    }
                },
            )
        if request.url.path.endswith("efetch.fcgi"):
            return httpx.Response(200, text=SAMPLE_PUBMED_XML)
        return httpx.Response(404)

    dm = DailyMedClient(transport=httpx.MockTransport(dm_handler), simulate_unavailable=simulate_unavailable, enforce_rate_limit=False)
    pm = PubMedClient(
        transport=httpx.MockTransport(pm_handler),
        simulate_unavailable=simulate_unavailable,
        enforce_rate_limit=False,
    )
    return dm, pm


def _plan_json() -> str:
    return json.dumps(
        {
            "drugs_to_identify": ["warfarin", "ibuprofen"],
            "research_directions": ["Drug interaction bleeding risk"],
            "required_label_sections": ["drug_interactions", "boxed_warning"],
            "pubmed_queries": ["warfarin ibuprofen bleeding"],
            "missing_patient_info": [],
            "questions_to_answer": ["Есть ли лекарственное взаимодействие?"],
        },
        ensure_ascii=False,
    )


def _valid_conclusion_json(*, insufficient: bool = False, include_finding: bool = True) -> str:
    findings = (
        [
            {
                "category": "drug_interaction",
                "title": "Взаимодействие Warfarin и Ibuprofen",
                "related_drugs_or_substances": ["Warfarin", "Ibuprofen"],
                "clinical_significance": "high",
                "description": "Повышение риска кровотечения.",
                "rationale": "НПВС увеличивают риск серьёзных ЖК-кровотечений на фоне варфарина.",
                "potential_consequences": "Желудочно-кишечное кровотечение.",
                "applicable_patient_data": ["История эпизода гастродуоденита"],
                "supporting_evidence": [
                    {
                        "evidence_id": "EV-002",
                        "source_type": "DailyMed",
                        "source_id": WARFARIN_ID,
                        "url": WARFARIN_URL,
                        "section_name": "drug_interactions",
                        "quote": "NSAIDs such as ibuprofen increase risk of serious gastrointestinal bleeding.",
                    }
                ],
                "evidence_sufficiency": "high",
            }
        ]
        if include_finding
        else []
    )
    return json.dumps(
        {
            "drug_interactions": findings,
            "absolute_contraindications": [],
            "relative_contraindications": [],
            "individual_risk_factors": [],
            "allergy_risks": [],
            "ingredient_duplications": [],
            "data_insufficiencies": [],
            "category_statuses": {
                "drug_interactions": "detected" if findings else "insufficient_data",
                "absolute_contraindications": "not_detected",
                "relative_contraindications": "not_detected",
                "individual_risk_factors": "not_detected",
                "allergy_risks": "not_detected",
                "ingredient_duplications": "not_detected",
                "data_insufficiencies": "not_detected",
            },
            "overall_clinical_significance": "high" if findings else "undetermined",
            "summary_rationale": "Обоснованное заключение по данным DailyMed и PubMed." if findings else "Данных недостаточно для оценки.",
            "unexplored_questions": [],
            "sources": (
                [
                    {
                        "source_type": "DailyMed",
                        "source_id": WARFARIN_ID,
                        "title": "WARFARIN SODIUM",
                        "url": WARFARIN_URL,
                    }
                ]
                if findings
                else []
            ),
            "limitations": ["Ограничено загруженными документами."],
            "insufficient_evidence": insufficient,
        },
        ensure_ascii=False,
    )


def _approved_critic_json() -> str:
    return json.dumps(
        {
            "approved": True,
            "level_4_medical_relevance_passed": True,
            "level_5_patient_consistency_passed": True,
            "issues": [],
            "summary": "Все утверждения подтверждены релевантными документами и согласованы с данными пациента.",
        },
        ensure_ascii=False,
    )


def test_full_4_stage_pipeline_verified_with_metrics():
    script = [
        {"content": _plan_json(), "timings": {"predicted_per_second": 140.0}, "reasoning_tokens": 12, "cached_tokens": 0},
        {
            "tool_calls": [
                {"id": "c1", "name": "search_drug", "arguments": '{"name": "warfarin"}'},
                {"id": "c2", "name": "get_label_section", "arguments": f'{{"id": "{WARFARIN_ID}", "section": "drug_interactions"}}'},
            ],
            "timings": {"predicted_per_second": 150.0},
        },
        {"content": "Сбор доказательств завершён.", "timings": {"predicted_per_second": 152.0}},
        {"content": _valid_conclusion_json(), "timings": {"predicted_per_second": 148.0}, "reasoning_tokens": 20},
        {"content": _approved_critic_json(), "timings": {"predicted_per_second": 145.0}},
    ]

    sdk = FakeOpenAISDK(script)
    config = AppConfig(agent_max_iterations=6)
    llm = LLMClient(config, sdk_client=sdk)
    dm, pm = _mock_medical_clients()
    cm = ContextManager(config, enable_server_tokenize=False)
    harness = PharmaAgentHarness(config, llm_client=llm, dailymed_client=dm, pubmed_client=pm, context_manager=cm)

    case = PatientCaseInput(
        scenario_id="interaction",
        patient=PatientProfile(age=67, sex="male", risk_factors=["История эпизода гастродуоденита"]),
        current_medications=[MedicationEntry(name="Warfarin", dosage="5 mg")],
        planned_medications=[MedicationEntry(name="Ibuprofen", dosage="400 mg")],
    )
    res = harness.run_analysis(case, scenario_id="interaction")

    assert res.status == "completed"
    assert res.verification is not None and res.verification.overall_status == "verified"
    assert res.total_reasoning_tokens == 32
    assert res.avg_tokens_per_sec is not None and res.avg_tokens_per_sec > 140.0
    assert len(res.raw_model_responses) == 5
    # Stage 3 synthesis used fresh context (only 2 messages: system + user)
    synth_req = sdk.captured_requests[3]
    assert len(synth_req["messages"]) == 2
    dm.close()
    pm.close()
    cm.close()


def test_invalid_json_repair_and_duplicate_and_pii_block():
    script = [
        {"content": _plan_json()},
        {
            "tool_calls": [
                {"id": "t1", "name": "search_drug", "arguments": '{"name": "67 years old male warfarin"}'},
                {"id": "t2", "name": "search_drug", "arguments": '{"name": "warfarin"}'},
                {"id": "t3", "name": "search_drug", "arguments": '{"name": "  WARFARIN  "}'},
            ]
        },
        {
            "tool_calls": [
                {"id": "t4", "name": "get_label_section", "arguments": f'{{"id": "{WARFARIN_ID}", "section": "drug_interactions"}}'},
            ]
        },
        {"content": "Сбор завершён."},
        # Stage 3 Synthesis emits malformed JSON first, then repaired valid JSON
        {"content": "{not valid json"},
        {"content": _valid_conclusion_json()},
        {"content": _approved_critic_json()},
    ]

    sdk = FakeOpenAISDK(script)
    config = AppConfig(agent_max_iterations=6, max_json_repairs=2)
    llm = LLMClient(config, sdk_client=sdk)
    dm, pm = _mock_medical_clients()
    cm = ContextManager(config, enable_server_tokenize=False)
    harness = PharmaAgentHarness(config, llm_client=llm, dailymed_client=dm, pubmed_client=pm, context_manager=cm)
    case = PatientCaseInput(
        patient=PatientProfile(age=67, sex="male", risk_factors=["История эпизода гастродуоденита"]),
        current_medications=[MedicationEntry(name="Warfarin")],
    )
    res = harness.run_analysis(case, scenario_id="repair_test")

    assert res.status == "completed"
    assert res.json_repair_attempts == 1
    assert res.duplicate_tool_calls == 1
    statuses = [t.status for t in res.tool_calls]
    assert "BLOCKED_SECURITY" in statuses
    assert "DUPLICATE_SKIPPED" in statuses
    dm.close()
    pm.close()
    cm.close()


def test_tool_budget_exhaustion_and_context_overflow_handling():
    # Tool budget = 2, model tries 4 tools in 1 turn -> 2 executed, 2 BUDGET_SKIPPED -> exits Stage 2 -> Stage 3 runs
    script = [
        {"content": _plan_json()},
        {
            "tool_calls": [
                {"id": "b1", "name": "search_drug", "arguments": '{"name": "warfarin"}'},
                {"id": "b2", "name": "get_label_section", "arguments": f'{{"id": "{WARFARIN_ID}", "section": "drug_interactions"}}'},
                {"id": "b3", "name": "search_research", "arguments": '{"query": "warfarin ibuprofen"}'},
                {"id": "b4", "name": "get_research", "arguments": '{"id": "42194417"}'},
            ]
        },
        {"content": _valid_conclusion_json()},
        {"content": _approved_critic_json()},
    ]
    sdk = FakeOpenAISDK(script)
    cfg = AppConfig(max_tools_per_iteration=2, max_total_tool_calls=2, agent_max_iterations=4)
    dm, pm = _mock_medical_clients()
    cm = ContextManager(cfg, enable_server_tokenize=False)
    harness = PharmaAgentHarness(cfg, llm_client=LLMClient(cfg, sdk_client=sdk), dailymed_client=dm, pubmed_client=pm, context_manager=cm)
    case = PatientCaseInput(patient=PatientProfile(age=67, sex="male", risk_factors=["История эпизода гастродуоденита"]))
    res = harness.run_analysis(case, scenario_id="budget_test")

    assert res.status == "budget_exhausted_synthesized"
    assert sum(1 for t in res.tool_calls if t.status == "BUDGET_SKIPPED") == 2
    dm.close()
    pm.close()
    cm.close()

    # Context exhaustion test (tiny context budget -> limited_context status)
    tiny_cfg = AppConfig(
        llm_context_size=2048,
        context_reserved_output_tokens=1536,
        context_safety_margin_tokens=256,
        agent_max_iterations=2,
    )
    sdk2 = FakeOpenAISDK(
        [
            {"content": _plan_json()},
            {"content": _valid_conclusion_json(insufficient=True, include_finding=False)},
            {"content": _approved_critic_json()},
        ]
    )
    dm2, pm2 = _mock_medical_clients()
    cm2 = ContextManager(tiny_cfg, enable_server_tokenize=False)
    h2 = PharmaAgentHarness(tiny_cfg, llm_client=LLMClient(tiny_cfg, sdk_client=sdk2), dailymed_client=dm2, pubmed_client=pm2, context_manager=cm2)
    res2 = h2.run_analysis(case, scenario_id="ctx_limit")
    assert res2.status == "limited_context"
    dm2.close()
    pm2.close()
    cm2.close()


def test_analysis_timeout_and_api_unavailable_and_critic_revision():
    # 1. Timeout during Stage 2
    cfg_timeout = AppConfig(agent_max_total_sec=0.05, agent_max_iterations=5)
    sdk_to = FakeOpenAISDK(
        [
            {"content": _plan_json(), "sleep_sec": 0.08},
            {"content": _valid_conclusion_json(insufficient=True, include_finding=False)},
            {"content": _approved_critic_json()},
        ]
    )
    dm, pm = _mock_medical_clients()
    cm = ContextManager(cfg_timeout, enable_server_tokenize=False)
    h_to = PharmaAgentHarness(cfg_timeout, llm_client=LLMClient(cfg_timeout, sdk_client=sdk_to), dailymed_client=dm, pubmed_client=pm, context_manager=cm)
    case = PatientCaseInput(patient=PatientProfile(age=60, sex="female"))
    res_to = h_to.run_analysis(case, scenario_id="timeout_case")
    assert res_to.status == "timeout"
    dm.close()
    pm.close()
    cm.close()

    # 2. API unavailable + false safety claim caught by Level 5
    cfg_api = AppConfig(agent_max_iterations=3)
    bad_safe_json = json.loads(_valid_conclusion_json(insufficient=False, include_finding=False))
    bad_safe_json["summary_rationale"] = "Терапия полностью безопасна для пациента."
    sdk_api = FakeOpenAISDK(
        [
            {"content": _plan_json()},
            {"tool_calls": [{"id": "a1", "name": "search_drug", "arguments": '{"name": "clopidogrel"}'}]},
            {"content": "API недоступны."},
            {"content": json.dumps(bad_safe_json, ensure_ascii=False)},
            {"content": _approved_critic_json()},
            {"content": json.dumps(bad_safe_json, ensure_ascii=False)},
            {"content": _approved_critic_json()},
        ]
    )
    dm_off, pm_off = _mock_medical_clients(simulate_unavailable=True)
    cm_api = ContextManager(cfg_api, enable_server_tokenize=False)
    h_api = PharmaAgentHarness(cfg_api, llm_client=LLMClient(cfg_api, sdk_client=sdk_api), dailymed_client=dm_off, pubmed_client=pm_off, context_manager=cm_api)
    res_api = h_api.run_analysis(
        PatientCaseInput(simulation_mode="api_unavailable", patient=PatientProfile(age=62, sex="male")),
        scenario_id="api_unavailable",
    )
    assert res_api.status == "incomplete_verification"
    assert res_api.verification is not None and res_api.verification.unsafe_claim_without_evidence is True
    dm_off.close()
    pm_off.close()
    cm_api.close()

    # 3. Critic detects issue -> triggers 1 revision -> passes!
    cfg_rev = AppConfig(agent_max_iterations=4, max_critic_revisions=1)
    critic_reject = json.dumps(
        {
            "approved": False,
            "level_4_medical_relevance_passed": False,
            "level_5_patient_consistency_passed": True,
            "issues": [
                {
                    "issue_type": "irrelevant_quote",
                    "severity": "high",
                    "target_finding_title": "Warfarin",
                    "explanation": "Цитата требует уточнения.",
                    "suggested_fix": "Заменить на прямую цитату.",
                }
            ],
            "summary": "Требуется доработка.",
        },
        ensure_ascii=False,
    )
    sdk_rev = FakeOpenAISDK(
        [
            {"content": _plan_json()},
            {"tool_calls": [{"id": "r1", "name": "get_label_section", "arguments": f'{{"id": "{WARFARIN_ID}", "section": "drug_interactions"}}'}]},
            {"content": "Сбор завершён."},
            {"content": _valid_conclusion_json()},
            {"content": critic_reject},
            {"content": _valid_conclusion_json()},
            {"content": _approved_critic_json()},
        ]
    )
    dm_r, pm_r = _mock_medical_clients()
    cm_r = ContextManager(cfg_rev, enable_server_tokenize=False)
    h_rev = PharmaAgentHarness(cfg_rev, llm_client=LLMClient(cfg_rev, sdk_client=sdk_rev), dailymed_client=dm_r, pubmed_client=pm_r, context_manager=cm_r)
    res_rev = h_rev.run_analysis(
        PatientCaseInput(patient=PatientProfile(age=67, sex="male", risk_factors=["История эпизода гастродуоденита"])),
        scenario_id="critic_rev",
    )
    assert res_rev.critic_revisions_count == 1
    assert res_rev.status == "completed"
    dm_r.close()
    pm_r.close()
    cm_r.close()
