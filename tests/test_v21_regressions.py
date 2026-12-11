"""Regression tests for v2.1.0 MedGemma 2 E4B fixes and edge cases."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from openai import BadRequestError
from pydantic import ValidationError

from pharma_agent.agent import PharmaAgentHarness, parse_conclusion_payload, parse_strict_model
from pharma_agent.clients.llm import LLMClient
from pharma_agent.config import AppConfig
from pharma_agent.context_manager import ContextManager
from pharma_agent.evidence_store import EvidenceStore
from pharma_agent.models import (
    ClinicalConclusion,
    CompactConclusionDraft,
    MedicationEntry,
    PatientCaseInput,
    PatientProfile,
    ResearchPlan,
)
from pharma_agent.prompts import (
    COMPACT_CONCLUSION_SCHEMA_TEXT,
    CRITIC_SYSTEM_PROMPT,
    PLANNING_SYSTEM_PROMPT,
    SYNTHESIS_SYSTEM_PROMPT,
    build_json_repair_prompt,
)
from tests.test_agent_harness import (
    WARFARIN_ID,
    WARFARIN_URL,
    FakeToolCall,
    _approved_critic_json,
    _mock_medical_clients,
    _plan_json,
)


class RichFakeOpenAISDK:
    """Mock SDK capturing full request kwargs and returning configurable finish_reason & reasoning_content."""

    def __init__(self, scripted_steps: list[dict[str, Any]], model_id: str = "google_medgemma-2-4b-it") -> None:
        self._steps = list(scripted_steps)
        self._idx = 0
        self.captured_requests: list[dict[str, Any]] = []
        self.models = SimpleNamespace(list=lambda: SimpleNamespace(data=[SimpleNamespace(id=model_id)]))
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> Any:
        self.captured_requests.append(kwargs)
        step = self._steps[min(self._idx, len(self._steps) - 1)]
        self._idx += 1

        if step.get("raise_bad_request_on_extra_body") and "extra_body" in kwargs:
            req = httpx.Request("POST", "http://127.0.0.1:8080/v1/chat/completions")
            resp = httpx.Response(400, request=req)
            raise BadRequestError("unknown parameter chat_template_kwargs", response=resp, body={})

        tool_calls = [
            FakeToolCall(tc["id"], tc["name"], tc["arguments"])
            for tc in step.get("tool_calls", [])
        ]
        msg_extra: dict[str, Any] = {}
        if "reasoning_content" in step:
            msg_extra["reasoning_content"] = step["reasoning_content"]
        msg = SimpleNamespace(
            content=step.get("content", ""),
            tool_calls=tool_calls,
            reasoning_content=step.get("reasoning_content"),
            model_extra=msg_extra,
        )
        finish = step.get("finish_reason") or ("tool_calls" if tool_calls else "stop")
        choice = SimpleNamespace(message=msg, finish_reason=finish)
        usage = SimpleNamespace(
            prompt_tokens=step.get("prompt_tokens", 150),
            completion_tokens=step.get("completion_tokens", 60),
            total_tokens=step.get("prompt_tokens", 150) + step.get("completion_tokens", 60),
        )
        extra = {"timings": step.get("timings", {"predicted_per_second": 142.0})}
        return SimpleNamespace(id="chatcmpl_test", choices=[choice], usage=usage, model_extra=extra)


def _compact_draft_json(evidence_id: str = "EV-002", quote: str = "NSAIDs such as ibuprofen increase risk of serious gastrointestinal bleeding.") -> str:
    return json.dumps(
        {
            "findings": [
                {
                    "category": "drug_interaction",
                    "title": "Взаимодействие Warfarin и Ibuprofen",
                    "related_drugs_or_substances": ["Warfarin", "Ibuprofen"],
                    "clinical_significance": "high",
                    "description": "Повышенный риск ЖК-кровотечения.",
                    "rationale": "Согласно инструкции DailyMed, НПВС усиливают риск кровотечения на фоне варфарина.",
                    "potential_consequences": "Желудочно-кишечное кровотечение.",
                    "applicable_patient_data": ["История эпизода гастродуоденита"],
                    "supporting_evidence": [
                        {
                            "evidence_id": evidence_id,
                            "quote": quote,
                        }
                    ],
                    "evidence_sufficiency": "high",
                }
            ],
            "empty_category_statuses": {
                "absolute_contraindications": "not_detected",
                "relative_contraindications": "not_detected",
                "individual_risk_factors": "not_detected",
                "allergy_risks": "not_detected",
                "ingredient_duplications": "not_detected",
                "data_insufficiencies": "not_detected",
            },
            "overall_clinical_significance": "high",
            "summary_rationale": "Выявлено клинически значимое взаимодействие варфарина и ибупрофена по данным DailyMed.",
            "unexplored_questions": [],
            "limitations": ["Ограничено загруженными фрагментами DailyMed."],
            "insufficient_evidence": False,
        },
        ensure_ascii=False,
    )


def test_prompts_embed_schema_and_repair_avoids_3500_truncation():
    assert "ResearchPlan" in PLANNING_SYSTEM_PROMPT and "drugs_to_identify" in PLANNING_SYSTEM_PROMPT
    assert "CompactConclusionDraft" in SYNTHESIS_SYSTEM_PROMPT and "evidence_id" in SYNTHESIS_SYSTEM_PROMPT
    assert "CriticReview" in CRITIC_SYSTEM_PROMPT and "level_4_medical_relevance_passed" in CRITIC_SYSTEM_PROMPT

    long_invalid = '{"summary_rationale": "' + ("x" * 5200) + '"}'
    repair_prompt = build_json_repair_prompt(long_invalid, "Missing findings", COMPACT_CONCLUSION_SCHEMA_TEXT, max_raw_chars=10000)
    assert len(repair_prompt) > 5500
    assert "[TRUNCATED_FOR_CONTEXT_BUDGET" not in repair_prompt
    assert "CompactConclusionDraft" in repair_prompt


def test_compact_schema_hydration_and_no_json_schema_default():
    script = [
        {"content": _plan_json()},
        {"tool_calls": [{"id": "c1", "name": "get_label_section", "arguments": f'{{"id": "{WARFARIN_ID}", "section": "drug_interactions"}}'}]},
        {"content": "Сбор доказательств завершён."},
        {
            "content": _compact_draft_json(evidence_id="EV-001"),
            "reasoning_content": "Checking EV-001 quote from DailyMed drug_interactions.",
        },
        {"content": _approved_critic_json()},
    ]
    sdk = RichFakeOpenAISDK(script)
    config = AppConfig()  # v2.1 defaults: llm_use_json_schema=False + per-stage max_tokens
    assert config.llm_use_json_schema is False
    dm, pm = _mock_medical_clients()
    cm = ContextManager(config, enable_server_tokenize=False)
    harness = PharmaAgentHarness(
        config,
        llm_client=LLMClient(config, sdk_client=sdk),
        dailymed_client=dm,
        pubmed_client=pm,
        context_manager=cm,
    )
    case = PatientCaseInput(
        scenario_id="interaction",
        patient=PatientProfile(age=67, sex="male", risk_factors=["История эпизода гастродуоденита"]),
        current_medications=[MedicationEntry(name="Warfarin")],
        planned_medications=[MedicationEntry(name="Ibuprofen")],
    )
    res = harness.run_analysis(case, scenario_id="interaction")

    assert res.harness_version == "2.1.0"
    assert res.status == "completed"
    assert res.verification is not None and res.verification.overall_status == "verified"
    assert res.conclusion is not None
    assert res.conclusion.category_statuses.drug_interactions == "detected"
    assert len(res.conclusion.sources) == 1
    assert res.conclusion.sources[0].source_id == WARFARIN_ID
    assert res.conclusion.sources[0].url == WARFARIN_URL
    assert res.conclusion.drug_interactions[0].supporting_evidence[0].section_name == "drug_interactions"
    assert "Учебный исследовательский прототип" in res.conclusion.disclaimer

    # Verify response_format was NOT sent when LLM_USE_JSON_SCHEMA=false
    for req in sdk.captured_requests:
        assert "response_format" not in req

    # Verify per-stage max_tokens values
    assert sdk.captured_requests[0]["max_tokens"] == 1024  # planning
    assert sdk.captured_requests[1]["max_tokens"] == 1024  # evidence_collection
    assert sdk.captured_requests[3]["max_tokens"] == 4096  # synthesis
    assert sdk.captured_requests[4]["max_tokens"] == 1536  # critic

    # Verify reasoning_content & raw_api_response preservation
    synth_telemetry = [c for c in res.llm_calls if c.stage == "synthesis"][0]
    assert synth_telemetry.reasoning_content == "Checking EV-001 quote from DailyMed drug_interactions."
    assert synth_telemetry.raw_api_response.get("id") == "chatcmpl_test"
    assert synth_telemetry.request_params.get("max_tokens") == 4096

    dm.close()
    pm.close()
    cm.close()


def test_empty_length_response_never_repeats_identical_request():
    script = [
        {"content": _plan_json()},
        {"tool_calls": [{"id": "c1", "name": "get_label_section", "arguments": f'{{"id": "{WARFARIN_ID}", "section": "drug_interactions"}}'}]},
        {"content": "Сбор завершён."},
        # Attempt 1: json_schema=True hits 4096 length with empty content!
        {"content": "", "finish_reason": "length", "completion_tokens": 4096, "reasoning_content": "Long thinking..."},
        # Attempt 2: fallback disables response_format & forces reasoning_mode=off -> succeeds!
        {"content": _compact_draft_json(evidence_id="EV-001"), "finish_reason": "stop"},
        {"content": _approved_critic_json()},
    ]
    sdk = RichFakeOpenAISDK(script)
    config = AppConfig(llm_use_json_schema=True, max_json_repairs=2)
    dm, pm = _mock_medical_clients()
    cm = ContextManager(config, enable_server_tokenize=False)
    harness = PharmaAgentHarness(
        config,
        llm_client=LLMClient(config, sdk_client=sdk),
        dailymed_client=dm,
        pubmed_client=pm,
        context_manager=cm,
    )
    case = PatientCaseInput(
        patient=PatientProfile(age=67, sex="male", risk_factors=["История эпизода гастродуоденита"]),
        current_medications=[MedicationEntry(name="Warfarin")],
        planned_medications=[MedicationEntry(name="Ibuprofen")],
    )
    res = harness.run_analysis(case, scenario_id="empty_length")

    assert res.status == "completed"
    assert res.json_repair_attempts == 1
    first_synth_req = sdk.captured_requests[3]
    retry_synth_req = sdk.captured_requests[4]
    assert "response_format" in first_synth_req
    assert "response_format" not in retry_synth_req
    assert retry_synth_req.get("extra_body") == {"chat_template_kwargs": {"enable_thinking": False}}
    assert retry_synth_req["messages"][-1]["role"] == "user"
    assert "finish_reason=length" in retry_synth_req["messages"][-1]["content"]

    dm.close()
    pm.close()
    cm.close()


def test_empty_length_exhausted_aborts_without_identical_retries():
    script = [
        {"content": _plan_json()},
        {"content": "Сбор завершён."},
        {"content": "", "finish_reason": "length", "completion_tokens": 4096},
        {"content": "", "finish_reason": "length", "completion_tokens": 4096},
        {"content": "", "finish_reason": "length", "completion_tokens": 4096},
    ]
    sdk = RichFakeOpenAISDK(script)
    config = AppConfig(llm_use_json_schema=True, max_json_repairs=2)
    dm, pm = _mock_medical_clients()
    cm = ContextManager(config, enable_server_tokenize=False)
    harness = PharmaAgentHarness(
        config,
        llm_client=LLMClient(config, sdk_client=sdk),
        dailymed_client=dm,
        pubmed_client=pm,
        context_manager=cm,
    )
    case = PatientCaseInput(patient=PatientProfile(age=67, sex="male"))
    res = harness.run_analysis(case, scenario_id="empty_exhausted")
    assert res.status == "error"
    # Second synthesis retry has identical signature to first retry (same fallback prompt + off + no schema),
    # so the identical-request guard stops after 1 repair rather than repeating the exact same call!
    assert res.json_repair_attempts <= 2
    synth_and_repair_reqs = [json.dumps(r, sort_keys=True, ensure_ascii=False) for r in sdk.captured_requests[2:]]
    assert len(synth_and_repair_reqs) == len(set(synth_and_repair_reqs))

    dm.close()
    pm.close()
    cm.close()


def test_root_wrapper_unwrapping_and_type_coercion_vs_missing_required_fields():
    store = EvidenceStore()
    store.add_snippet(
        source_type="DailyMed",
        source_id=WARFARIN_ID,
        document_title="WARFARIN SODIUM",
        url=WARFARIN_URL,
        section_name="drug_interactions",
        original_text="NSAIDs such as ibuprofen increase risk of serious gastrointestinal bleeding.",
        published_or_updated_at="2026",
        tool_name="get_label_section",
    )

    wrapped = json.dumps(
        {
            "clinical_conclusion": {
                "findings": [
                    {
                        "category": "drug_interaction",
                        "title": "Warfarin + Ibuprofen",
                        "related_drugs_or_substances": "Warfarin, Ibuprofen",
                        "clinical_significance": "high",
                        "description": "Повышенный риск кровотечений.",
                        "rationale": "Подтверждено в инструкции.",
                        "potential_consequences": "ЖК-кровотечение.",
                        "applicable_patient_data": "История эпизода гастродуоденита",
                        "supporting_evidence": {
                            "evidence_id": "EV-001",
                            "quote": "NSAIDs such as ibuprofen increase risk of serious gastrointestinal bleeding.",
                        },
                        "evidence_sufficiency": "high",
                    }
                ],
                "overall_clinical_significance": "high",
                "summary_rationale": "Выявлено взаимодействие.",
                "limitations": "Ограничено фрагментами.",
                "insufficient_evidence": False,
            }
        },
        ensure_ascii=False,
    )
    conclusion, nonexistent = parse_conclusion_payload(wrapped, store)
    assert isinstance(conclusion, ClinicalConclusion)
    assert nonexistent == []
    assert conclusion.drug_interactions[0].applicable_patient_data == ["История эпизода гастродуоденита"]

    # Genuinely missing required medical fields must STILL be rejected!
    missing_rationale = json.dumps(
        {
            "clinical_conclusion": {
                "findings": [
                    {
                        "category": "drug_interaction",
                        "title": "Warfarin + Ibuprofen",
                        "related_drugs_or_substances": ["Warfarin"],
                        "clinical_significance": "high",
                        "description": "Описание.",
                        "rationale": "",
                        "potential_consequences": "Кровотечение.",
                        "applicable_patient_data": ["Возраст 67"],
                        "supporting_evidence": [{"evidence_id": "EV-001", "quote": "NSAIDs"}],
                        "evidence_sufficiency": "high",
                    }
                ],
                "overall_clinical_significance": "high",
                "summary_rationale": "Резюме.",
                "limitations": ["Ограничение."],
            }
        },
        ensure_ascii=False,
    )
    with pytest.raises((ValidationError, ValueError)):
        parse_conclusion_payload(missing_rationale, store)


def test_nonexistent_evidence_id_strictly_fails_verification():
    script = [
        {"content": _plan_json()},
        {"tool_calls": [{"id": "c1", "name": "get_label_section", "arguments": f'{{"id": "{WARFARIN_ID}", "section": "drug_interactions"}}'}]},
        {"content": "Сбор завершён."},
        {"content": _compact_draft_json(evidence_id="EV-999")},
        {"content": _approved_critic_json()},
        {"content": _compact_draft_json(evidence_id="EV-999")},
        {"content": _approved_critic_json()},
    ]
    sdk = RichFakeOpenAISDK(script)
    config = AppConfig(max_critic_revisions=1)
    dm, pm = _mock_medical_clients()
    cm = ContextManager(config, enable_server_tokenize=False)
    harness = PharmaAgentHarness(
        config,
        llm_client=LLMClient(config, sdk_client=sdk),
        dailymed_client=dm,
        pubmed_client=pm,
        context_manager=cm,
    )
    case = PatientCaseInput(
        patient=PatientProfile(age=67, sex="male", risk_factors=["История эпизода гастродуоденита"]),
        current_medications=[MedicationEntry(name="Warfarin")],
        planned_medications=[MedicationEntry(name="Ibuprofen")],
    )
    res = harness.run_analysis(case, scenario_id="nonexistent_ev")

    assert res.status == "incomplete_verification"
    assert res.verification is not None
    assert res.verification.level_2_sources.status == "failed"
    assert res.verification.level_3_quotes.status == "failed"
    assert "EV-999" in res.verification.nonexistent_source_ids

    dm.close()
    pm.close()
    cm.close()


def test_stage2_search_without_fetch_steering_and_reasoning_fallback():
    script = [
        {"content": _plan_json()},
        # Turn 1: calls search_research without get_research
        {"tool_calls": [{"id": "s1", "name": "search_research", "arguments": '{"query": "warfarin ibuprofen bleeding"}'}]},
        # Turn 2: tries search_research AGAIN -> harness steers to get_research(42194417)!
        {"tool_calls": [{"id": "s2", "name": "search_research", "arguments": '{"query": "warfarin NSAID GI bleed"}'}]},
        # Turn 3: model obeys and calls get_research + get_label_section
        {
            "tool_calls": [
                {"id": "f1", "name": "get_research", "arguments": '{"id": "42194417"}'},
                {"id": "f2", "name": "get_label_section", "arguments": f'{{"id": "{WARFARIN_ID}", "section": "drug_interactions"}}'},
            ]
        },
        {"content": "Сбор завершён."},
        # Synthesis initially rejects extra_body chat_template_kwargs -> graceful fallback succeeds!
        {"content": _compact_draft_json(evidence_id="EV-002"), "raise_bad_request_on_extra_body": True},
        {"content": _compact_draft_json(evidence_id="EV-002")},
        {"content": _approved_critic_json()},
    ]
    sdk = RichFakeOpenAISDK(script)
    config = AppConfig(agent_max_iterations=8, reasoning_synthesis="off")
    dm, pm = _mock_medical_clients()
    cm = ContextManager(config, enable_server_tokenize=False)
    harness = PharmaAgentHarness(
        config,
        llm_client=LLMClient(config, sdk_client=sdk),
        dailymed_client=dm,
        pubmed_client=pm,
        context_manager=cm,
    )
    case = PatientCaseInput(
        patient=PatientProfile(age=67, sex="male", risk_factors=["История эпизода гастродуоденита"]),
        current_medications=[MedicationEntry(name="Warfarin")],
        planned_medications=[MedicationEntry(name="Ibuprofen")],
    )
    res = harness.run_analysis(case, scenario_id="steer_test")

    assert res.status == "completed"
    steered = [t for t in res.tool_calls if t.tool_name == "search_research" and t.status == "BUDGET_SKIPPED"]
    assert len(steered) == 1
    assert "42194417" in (steered[0].error_message or "")
    assert any(t.tool_name == "get_research" and t.status == "OK" for t in res.tool_calls)

    dm.close()
    pm.close()
    cm.close()
