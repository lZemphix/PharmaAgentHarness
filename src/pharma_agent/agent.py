"""4-stage agentic CDSS harness: Planning -> Evidence Collection -> Synthesis -> Verification & Critic."""

from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Protocol

from pydantic import BaseModel, ValidationError

from pharma_agent.clients.cache import MedicalAPICache
from pharma_agent.clients.dailymed import DailyMedClient
from pharma_agent.clients.llm import LLMCallResponse, LLMClient, LLMConnectionError
from pharma_agent.clients.pubmed import PubMedClient
from pharma_agent.config import AppConfig, ReasoningMode
from pharma_agent.context_manager import ContextManager, ContextSnapshot
from pharma_agent.evidence_store import EvidenceStore, hydrate_conclusion_from_store
from pharma_agent.models import (
    AgentRunResult,
    ClinicalConclusion,
    CompactConclusionDraft,
    CriticReview,
    LLMCallTelemetry,
    MultiLevelVerificationReport,
    PatientCaseInput,
    ResearchPlan,
    StageTiming,
    ToolCallLog,
)
from pharma_agent.prompts import (
    COMPACT_CONCLUSION_SCHEMA_TEXT,
    CRITIC_REVIEW_SCHEMA_TEXT,
    CRITIC_SYSTEM_PROMPT,
    EVIDENCE_SYSTEM_PROMPT,
    PLANNING_SYSTEM_PROMPT,
    RESEARCH_PLAN_SCHEMA_TEXT,
    SYNTHESIS_SYSTEM_PROMPT,
    build_critic_user_prompt,
    build_empty_or_length_fallback_prompt,
    build_evidence_user_prompt,
    build_json_repair_prompt,
    build_json_schema_for,
    build_planning_user_prompt,
    build_revision_prompt,
    build_synthesis_user_prompt,
)
from pharma_agent.tools import OPENAI_TOOLS, ToolExecutor
from pharma_agent.verification import merge_with_critic_review, run_programmatic_verification

THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL | re.IGNORECASE)

_WRAPPER_KEY_NAMES = {
    "clinical_conclusion",
    "compact_conclusion_draft",
    "conclusion",
    "research_plan",
    "critic_review",
    "result",
    "output",
    "response",
    "data",
    "draft",
}


class AgentObserver(Protocol):
    """Callback interface for real-time terminal telemetry."""

    def on_start(self, run_id: str, scenario_id: str, model_id: str, max_iterations: int) -> None: ...
    def on_stage_start(self, stage_name: str, description: str) -> None: ...
    def on_llm_step(
        self,
        stage: str,
        iteration: int,
        max_iterations: int,
        resp: LLMCallResponse,
        ctx: ContextSnapshot | None,
    ) -> None: ...
    def on_tool_result(self, log: ToolCallLog) -> None: ...
    def on_verification(self, report: MultiLevelVerificationReport) -> None: ...


class NullObserver:
    def on_start(self, run_id: str, scenario_id: str, model_id: str, max_iterations: int) -> None:
        return None

    def on_stage_start(self, stage_name: str, description: str) -> None:
        return None

    def on_llm_step(
        self,
        stage: str,
        iteration: int,
        max_iterations: int,
        resp: LLMCallResponse,
        ctx: ContextSnapshot | None,
    ) -> None:
        return None

    def on_tool_result(self, log: ToolCallLog) -> None:
        return None

    def on_verification(self, report: MultiLevelVerificationReport) -> None:
        return None


def strip_thinking_and_extract_json(raw_text: str) -> str:
    """Remove thinking blocks and markdown code fences without inventing fields."""
    cleaned = THINK_BLOCK_RE.sub("", raw_text or "").strip()
    m = JSON_FENCE_RE.search(cleaned)
    if m:
        return m.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        return cleaned[start : end + 1].strip()
    return cleaned


def unwrap_root_wrapper(data: dict[str, Any], expected_keys: set[str]) -> dict[str, Any]:
    """Deterministically unwrap single-key root wrappers like {'clinical_conclusion': {...}}."""
    current = data
    for _ in range(2):
        if len(current) != 1:
            break
        only_key, only_val = next(iter(current.items()))
        if not isinstance(only_val, dict):
            break
        norm_key = only_key.strip().lower().replace("-", "_").replace(" ", "_")
        if norm_key in _WRAPPER_KEY_NAMES or only_key not in expected_keys:
            current = only_val
        else:
            break
    return current


def _coerce_string_list_field(obj: dict[str, Any], field_name: str) -> None:
    """Coerce a scalar non-empty string into a 1-item list if schema requires list[str]."""
    val = obj.get(field_name)
    if isinstance(val, str):
        cleaned = val.strip()
        if cleaned:
            obj[field_name] = [cleaned]


def normalize_payload_structure(data: dict[str, Any], model_cls: type[BaseModel]) -> dict[str, Any]:
    """Perform safe deterministic structural cleanup without fabricating medical facts."""
    expected_keys = set(model_cls.model_fields.keys())
    unwrapped = unwrap_root_wrapper(dict(data), expected_keys)
    out = dict(unwrapped)

    if model_cls is ResearchPlan:
        for fname in (
            "drugs_to_identify",
            "research_directions",
            "required_label_sections",
            "pubmed_queries",
            "missing_patient_info",
            "questions_to_answer",
        ):
            _coerce_string_list_field(out, fname)
    elif model_cls in (CompactConclusionDraft, ClinicalConclusion):
        for fname in ("unexplored_questions", "limitations"):
            _coerce_string_list_field(out, fname)
        if isinstance(out.get("findings"), list):
            fixed_findings = []
            for item in out["findings"]:
                if isinstance(item, dict):
                    item_copy = dict(item)
                    _coerce_string_list_field(item_copy, "related_drugs_or_substances")
                    _coerce_string_list_field(item_copy, "applicable_patient_data")
                    if isinstance(item_copy.get("supporting_evidence"), dict):
                        item_copy["supporting_evidence"] = [item_copy["supporting_evidence"]]
                    fixed_findings.append(item_copy)
                else:
                    fixed_findings.append(item)
            out["findings"] = fixed_findings
        for cat_key in (
            "drug_interactions",
            "absolute_contraindications",
            "relative_contraindications",
            "individual_risk_factors",
            "allergy_risks",
            "ingredient_duplications",
            "data_insufficiencies",
        ):
            if isinstance(out.get(cat_key), list):
                fixed_items = []
                for item in out[cat_key]:
                    if isinstance(item, dict):
                        item_copy = dict(item)
                        _coerce_string_list_field(item_copy, "related_drugs_or_substances")
                        _coerce_string_list_field(item_copy, "applicable_patient_data")
                        if isinstance(item_copy.get("supporting_evidence"), dict):
                            item_copy["supporting_evidence"] = [item_copy["supporting_evidence"]]
                        fixed_items.append(item_copy)
                    else:
                        fixed_items.append(item)
                out[cat_key] = fixed_items
    elif model_cls is CriticReview:
        if isinstance(out.get("issues"), dict):
            out["issues"] = [out["issues"]]
    return out


def parse_strict_model(raw_text: str, model_cls: type[BaseModel]) -> Any:
    """Strictly parse JSON (after deterministic unwrapping/type cleanup) into Pydantic model."""
    json_str = strip_thinking_and_extract_json(raw_text)
    data = json.loads(json_str)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object for {model_cls.__name__}, got {type(data).__name__}.")
    cleaned = normalize_payload_structure(data, model_cls)
    return model_cls.model_validate(cleaned)


def parse_conclusion_payload(
    raw_text: str,
    store: EvidenceStore,
) -> tuple[ClinicalConclusion, list[str]]:
    """Parse either CompactConclusionDraft (hydrated from EvidenceStore) or legacy full ClinicalConclusion."""
    json_str = strip_thinking_and_extract_json(raw_text)
    data = json.loads(json_str)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object for conclusion, got {type(data).__name__}.")

    all_possible_keys = set(CompactConclusionDraft.model_fields.keys()) | set(ClinicalConclusion.model_fields.keys())
    unwrapped = unwrap_root_wrapper(data, all_possible_keys)

    legacy_category_keys = {
        "drug_interactions",
        "absolute_contraindications",
        "relative_contraindications",
        "individual_risk_factors",
        "allergy_risks",
        "ingredient_duplications",
        "data_insufficiencies",
    }
    has_legacy_categories = any(isinstance(unwrapped.get(k), list) for k in legacy_category_keys)

    if has_legacy_categories and "findings" not in unwrapped:
        normalized_legacy = normalize_payload_structure(unwrapped, ClinicalConclusion)
        return ClinicalConclusion.model_validate(normalized_legacy), []

    normalized_compact = normalize_payload_structure(unwrapped, CompactConclusionDraft)
    draft = CompactConclusionDraft.model_validate(normalized_compact)
    return hydrate_conclusion_from_store(draft, store)


def _request_signature(
    messages: list[dict[str, Any]],
    max_tokens: int,
    use_json_schema: bool,
    reasoning_mode: ReasoningMode,
) -> str:
    payload = json.dumps(
        {
            "messages": messages,
            "max_tokens": max_tokens,
            "use_json_schema": use_json_schema,
            "reasoning_mode": reasoning_mode,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _new_run_id() -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{ts}_{uuid.uuid4().hex[:6]}"


class PharmaAgentHarness:

    def __init__(
        self,
        config: AppConfig,
        llm_client: LLMClient | None = None,
        dailymed_client: DailyMedClient | None = None,
        pubmed_client: PubMedClient | None = None,
        context_manager: ContextManager | None = None,
        observer: AgentObserver | None = None,
    ) -> None:
        self._config = config
        self._llm = llm_client or LLMClient(config)
        self._dailymed = dailymed_client
        self._pubmed = pubmed_client
        self._context_manager = context_manager
        self._observer = observer or NullObserver()

    def run_analysis(self, case: PatientCaseInput, scenario_id: str = "scenario") -> AgentRunResult:
        t_start = time.perf_counter()
        run_id = _new_run_id()

        owns_dm = self._dailymed is None
        owns_pm = self._pubmed is None
        owns_cm = self._context_manager is None

        simulate_outage = (case.simulation_mode or "").strip().lower() == "api_unavailable"
        api_cache = (
            MedicalAPICache(
                cache_dir=self._config.medical_cache_dir,
                mode=self._config.medical_api_mode,
                persistent_enabled=self._config.enable_persistent_cache,
            )
            if self._config.medical_api_mode != "live" or self._config.enable_persistent_cache
            else None
        )

        dailymed = self._dailymed or DailyMedClient(
            timeout_sec=self._config.tool_http_timeout_sec,
            simulate_unavailable=simulate_outage,
            cache=api_cache,
        )
        pubmed = self._pubmed or PubMedClient(
            tool=self._config.ncbi_tool,
            email=self._config.ncbi_email,
            api_key=self._config.ncbi_api_key,
            timeout_sec=self._config.tool_http_timeout_sec,
            simulate_unavailable=simulate_outage,
            cache=api_cache,
        )
        cm = self._context_manager or ContextManager(self._config)
        store = EvidenceStore()
        executor = ToolExecutor(
            dailymed=dailymed,
            pubmed=pubmed,
            evidence_store=store,
            patient_case=case,
            max_output_chars=self._config.max_tool_output_chars,
            max_total_tool_calls=self._config.max_total_tool_calls,
        )

        llm_calls: list[LLMCallTelemetry] = []
        tool_logs: list[ToolCallLog] = []
        raw_responses: list[dict[str, Any]] = []
        stage_timings = StageTiming()

        model_id = self._config.llm_model or "unknown"
        plan: ResearchPlan | None = None
        conclusion: ClinicalConclusion | None = None
        verification: MultiLevelVerificationReport | None = None
        json_repairs = 0
        critic_revisions = 0
        evidence_iterations = 0
        budget_exhausted = False
        timed_out = False
        context_limited = False
        errors_count = 0

        def _record_llm_call(
            stage: Any,
            iteration: int,
            resp: LLMCallResponse,
            ctx: ContextSnapshot | None,
        ) -> None:
            llm_calls.append(
                LLMCallTelemetry(
                    stage=stage,
                    iteration=iteration,
                    model=model_id,
                    max_tokens_requested=resp.max_tokens_requested,
                    prompt_tokens=resp.prompt_tokens,
                    completion_tokens=resp.completion_tokens,
                    total_tokens=resp.total_tokens,
                    reasoning_tokens=resp.reasoning_tokens,
                    cached_tokens=resp.cached_tokens,
                    latency_sec=resp.latency_sec,
                    tokens_per_sec=resp.tokens_per_sec,
                    finish_reason=resp.finish_reason,
                    context_tokens_used=ctx.tokens_used if ctx else 0,
                    context_limit=ctx.context_limit if ctx else self._config.llm_context_size,
                    context_utilization_ratio=ctx.utilization_ratio if ctx else 0.0,
                    tool_calls_count=len(resp.tool_calls),
                    raw_response_text=resp.content or "",
                    reasoning_content=resp.reasoning_content,
                    request_params=resp.request_params,
                    raw_api_response=resp.raw_api_response,
                )
            )
            raw_responses.append(
                {
                    "stage": stage,
                    "iteration": iteration,
                    "content": resp.content or "",
                    "reasoning_content": resp.reasoning_content,
                    "tool_calls": resp.tool_calls,
                    "finish_reason": resp.finish_reason,
                    "request_params": resp.request_params,
                    "raw_api_response": resp.raw_api_response,
                }
            )

        try:
            model_id = self._llm.discover_model()
            self._observer.on_start(run_id, scenario_id, model_id, self._config.agent_max_iterations)

            # ================================================================
            # STAGE 1: RESEARCH PLANNING
            # ================================================================
            self._observer.on_stage_start("planning", "Этап 1: Планирование исследования")
            t_s1 = time.perf_counter()
            plan_messages = [
                {"role": "system", "content": PLANNING_SYSTEM_PROMPT},
                {"role": "user", "content": build_planning_user_prompt(case)},
            ]
            plan_ctx = cm.measure_request(plan_messages)
            plan_max_tok = self._config.max_tokens_for_stage("planning")
            plan_reasoning = self._config.reasoning_for_stage("planning")
            plan_resp = self._llm.chat_completion(
                messages=plan_messages,
                model_id=model_id,
                response_schema=build_json_schema_for(ResearchPlan),
                schema_name="research_plan",
                reasoning_mode=plan_reasoning,
                max_tokens=plan_max_tok,
            )
            self._observer.on_llm_step("planning", 1, 1, plan_resp, plan_ctx)
            _record_llm_call("planning", 1, plan_resp, plan_ctx)

            plan, plan_repairs = self._parse_small_model_with_fallback(
                initial_resp=plan_resp,
                base_messages=plan_messages,
                model_cls=ResearchPlan,
                schema_name="research_plan",
                schema_guide=RESEARCH_PLAN_SCHEMA_TEXT,
                stage="planning",
                model_id=model_id,
                cm=cm,
                record_fn=_record_llm_call,
                base_max_tokens=plan_max_tok,
                base_reasoning=plan_reasoning,
            )
            json_repairs += plan_repairs
            if plan is None:
                # Fallback plan from structured input only (no clinical assumptions!)
                plan = ResearchPlan(
                    drugs_to_identify=[m.name for m in case.current_medications + case.planned_medications],
                    research_directions=["Проверка инструкций DailyMed и взаимодействий в PubMed"],
                    required_label_sections=["boxed_warning", "contraindications", "warnings_and_precautions", "drug_interactions"],
                    pubmed_queries=[],
                    missing_patient_info=[],
                    questions_to_answer=["Взаимодействия", "Противопоказания", "Аллергии", "Дублирование"],
                )
            stage_timings.planning_sec = time.perf_counter() - t_s1

            # ================================================================
            # STAGE 2: EVIDENCE COLLECTION
            # ================================================================
            self._observer.on_stage_start("evidence_collection", "Этап 2: Сбор медицинских доказательств")
            t_s2 = time.perf_counter()
            ev_messages: list[dict[str, Any]] = [
                {"role": "system", "content": EVIDENCE_SYSTEM_PROMPT},
                {"role": "user", "content": build_evidence_user_prompt(case, plan)},
            ]
            unexplored_questions = list(plan.questions_to_answer)
            stagnant_turns = 0
            consecutive_pubmed_searches_no_fetch = 0
            consecutive_dm_searches_no_fetch = 0
            ev_max_tok = self._config.max_tokens_for_stage("evidence_collection")
            ev_reasoning = self._config.reasoning_for_stage("evidence_collection")

            for it in range(1, self._config.agent_max_iterations + 1):
                if (time.perf_counter() - t_start) > self._config.agent_max_total_sec:
                    timed_out = True
                    break
                if executor.remaining_budget <= 0:
                    budget_exhausted = True
                    break

                ev_messages, ctx_snap, was_compacted = cm.compact_evidence_messages(ev_messages, OPENAI_TOOLS)
                if ctx_snap.exceeds_hard_limit:
                    context_limited = True
                    break

                ev_resp = self._llm.chat_completion(
                    messages=ev_messages,
                    tools=OPENAI_TOOLS,
                    tool_choice="auto",
                    model_id=model_id,
                    reasoning_mode=ev_reasoning,
                    max_tokens=ev_max_tok,
                )
                evidence_iterations += 1
                self._observer.on_llm_step("evidence_collection", it, self._config.agent_max_iterations, ev_resp, ctx_snap)
                _record_llm_call("evidence_collection", it, ev_resp, ctx_snap)

                if not ev_resp.tool_calls:
                    break

                docs_before = len(store.fetched_documents)
                snippets_before = len(store.snippets)
                remaining_iters = self._config.agent_max_iterations - it

                selected_calls = ev_resp.tool_calls[: self._config.max_tools_per_iteration]
                skipped_calls = ev_resp.tool_calls[self._config.max_tools_per_iteration :]

                ev_messages.append(
                    {
                        "role": "assistant",
                        "content": ev_resp.content or "",
                        "tool_calls": [
                            {
                                "id": tc["id"],
                                "type": "function",
                                "function": {
                                    "name": tc["name"],
                                    "arguments": tc["arguments"]
                                    if isinstance(tc["arguments"], str)
                                    else json.dumps(tc["arguments"]),
                                },
                            }
                            for tc in ev_resp.tool_calls
                        ],
                    }
                )

                turn_logs: list[ToolCallLog] = []
                steering_applied = False
                for tc in selected_calls:
                    # Steer repeated searches toward fetching pending DailyMed/PubMed documents
                    steered_outcome = self._maybe_steer_search_to_fetch(
                        iteration=it,
                        tool_name=tc["name"],
                        store=store,
                        remaining_iters=remaining_iters,
                        remaining_budget=executor.remaining_budget,
                        consecutive_pm_searches=consecutive_pubmed_searches_no_fetch,
                        consecutive_dm_searches=consecutive_dm_searches_no_fetch,
                    )
                    if steered_outcome is not None:
                        steering_applied = True
                        tool_logs.append(steered_outcome.log)
                        turn_logs.append(steered_outcome.log)
                        self._observer.on_tool_result(steered_outcome.log)
                        ev_messages.append(
                            {"role": "tool", "tool_call_id": tc["id"], "content": steered_outcome.content}
                        )
                        continue

                    outcome = executor.execute(it, tc["name"], tc["arguments"], stage="evidence_collection")
                    tool_logs.append(outcome.log)
                    turn_logs.append(outcome.log)
                    self._observer.on_tool_result(outcome.log)
                    if outcome.log.status in ("ERROR", "INVALID_ARGS", "BLOCKED_SECURITY"):
                        errors_count += 1
                    ev_messages.append(
                        {"role": "tool", "tool_call_id": tc["id"], "content": outcome.content}
                    )

                for tc in skipped_calls:
                    skip_msg = (
                        f"Skipped: exceeded max_tools_per_iteration={self._config.max_tools_per_iteration}. "
                        "Call only essential tools on the next turn."
                    )
                    skip_log = ToolCallLog(
                        stage="evidence_collection",
                        iteration=it,
                        tool_name=tc["name"],
                        arguments={},
                        status="BUDGET_SKIPPED",
                        error_message=skip_msg,
                    )
                    tool_logs.append(skip_log)
                    self._observer.on_tool_result(skip_log)
                    ev_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "content": json.dumps({"status": "skipped_per_turn_limit", "message": skip_msg}),
                        }
                    )

                # Update search-without-fetch counters for steering
                called_pm_search = any(l.tool_name == "search_research" and l.status == "OK" for l in turn_logs)
                called_pm_fetch = any(l.tool_name == "get_research" and l.status == "OK" for l in turn_logs)
                if called_pm_fetch:
                    consecutive_pubmed_searches_no_fetch = 0
                elif called_pm_search:
                    consecutive_pubmed_searches_no_fetch += 1

                called_dm_search = any(l.tool_name == "search_drug" and l.status == "OK" for l in turn_logs)
                called_dm_fetch = any(
                    l.tool_name in ("get_drug_label", "get_label_section") and l.status == "OK"
                    for l in turn_logs
                )
                if called_dm_fetch:
                    consecutive_dm_searches_no_fetch = 0
                elif called_dm_search:
                    consecutive_dm_searches_no_fetch += 1

                gained_new = (len(store.fetched_documents) > docs_before) or (len(store.snippets) > snippets_before)
                if (
                    not steering_applied
                    and not gained_new
                    and turn_logs
                    and all(
                        log.status in ("DUPLICATE_SKIPPED", "CACHED", "ERROR", "INVALID_ARGS", "BLOCKED_SECURITY")
                        for log in turn_logs
                    )
                ):
                    stagnant_turns += 1
                    if stagnant_turns >= 2:
                        break
                else:
                    stagnant_turns = 0
            else:
                budget_exhausted = True

            if budget_exhausted or timed_out or context_limited:
                unexplored_questions.append(
                    "Сбор доказательств был завершён досрочно из-за ограничения бюджета/времени/контекста; проверьте полноту разделов вручную."
                )
            stage_timings.evidence_collection_sec = time.perf_counter() - t_s2

            # ================================================================
            # STAGE 3: CONCLUSION SYNTHESIS (FRESH CONTEXT!)
            # ================================================================
            self._observer.on_stage_start("synthesis", "Этап 3: Синтез структурированного заключения (чистый контекст)")
            t_s3 = time.perf_counter()

            snippets = store.prioritized_snippets()
            base_synth_prompt = build_synthesis_user_prompt(
                case=case,
                plan=plan,
                unexplored_questions=unexplored_questions,
                api_errors=store.api_errors,
                context_limited=context_limited,
                omitted_evidence_ids=[],
            )
            packed = cm.build_synthesis_evidence_block(
                SYNTHESIS_SYSTEM_PROMPT,
                base_synth_prompt,
                snippets,
            )
            if packed.context_limited:
                context_limited = True
                base_synth_prompt = build_synthesis_user_prompt(
                    case=case,
                    plan=plan,
                    unexplored_questions=unexplored_questions,
                    api_errors=store.api_errors,
                    context_limited=True,
                    omitted_evidence_ids=packed.omitted_evidence_ids,
                )
                packed = cm.build_synthesis_evidence_block(
                    SYNTHESIS_SYSTEM_PROMPT,
                    base_synth_prompt,
                    snippets,
                )

            synth_user_prompt = base_synth_prompt.replace("{{EVIDENCE_PLACEHOLDER}}", packed.evidence_text)
            synth_messages: list[dict[str, Any]] = [
                {"role": "system", "content": SYNTHESIS_SYSTEM_PROMPT},
                {"role": "user", "content": synth_user_prompt},
            ]
            synth_ctx = packed.snapshot or cm.measure_request(synth_messages)
            synth_max_tok = self._config.max_tokens_for_stage("synthesis")
            synth_reasoning = self._config.reasoning_for_stage("synthesis")
            synth_resp = self._llm.chat_completion(
                messages=synth_messages,
                model_id=model_id,
                response_schema=build_json_schema_for(CompactConclusionDraft),
                schema_name="compact_conclusion_draft",
                reasoning_mode=synth_reasoning,
                max_tokens=synth_max_tok,
            )
            self._observer.on_llm_step("synthesis", 1, 1, synth_resp, synth_ctx)
            _record_llm_call("synthesis", 1, synth_resp, synth_ctx)

            conclusion, structural_errs, repairs_used = self._parse_with_repair(
                initial_resp=synth_resp,
                base_messages=synth_messages,
                model_id=model_id,
                cm=cm,
                store=store,
                record_fn=_record_llm_call,
            )
            json_repairs += repairs_used
            stage_timings.synthesis_sec = time.perf_counter() - t_s3

            # ================================================================
            # STAGE 4: MULTI-LEVEL VERIFICATION + CRITICAL LLM REVIEW
            # ================================================================
            self._observer.on_stage_start("verification", "Этап 4: Многоуровневая верификация и критическая проверка")
            t_s4 = time.perf_counter()

            if conclusion is not None:
                verification = run_programmatic_verification(
                    conclusion=conclusion,
                    store=store,
                    case=case,
                    structural_errors=structural_errs,
                )
                critic_review, critic_err, critic_repairs = self._run_critic(
                    case=case,
                    evidence_text=packed.evidence_text,
                    conclusion=conclusion,
                    prog_warnings=verification.warnings,
                    model_id=model_id,
                    cm=cm,
                    record_fn=_record_llm_call,
                )
                json_repairs += critic_repairs
                verification = merge_with_critic_review(verification, critic_review, critic_err)

                # Controlled revision cycle if verification failed and revisions allowed
                while (
                    verification.overall_status != "verified"
                    and critic_revisions < self._config.max_critic_revisions
                    and (time.perf_counter() - t_start) <= self._config.agent_max_total_sec
                ):
                    critic_revisions += 1
                    rev_messages = [
                        {"role": "system", "content": SYNTHESIS_SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": (
                                "### ДОКАЗАТЕЛЬСТВА ИЗ EVIDENCESTORE:\n"
                                + packed.evidence_text
                                + "\n\n"
                                + build_revision_prompt(conclusion, verification)
                            ),
                        },
                    ]
                    rev_ctx = cm.measure_request(rev_messages)
                    rev_resp = self._llm.chat_completion(
                        messages=rev_messages,
                        model_id=model_id,
                        response_schema=build_json_schema_for(CompactConclusionDraft),
                        schema_name="compact_conclusion_draft",
                        reasoning_mode=synth_reasoning,
                        max_tokens=synth_max_tok,
                    )
                    self._observer.on_llm_step("synthesis", critic_revisions + 1, self._config.max_critic_revisions + 1, rev_resp, rev_ctx)
                    _record_llm_call("synthesis", critic_revisions + 1, rev_resp, rev_ctx)

                    revised_conclusion, rev_struct_errs, rev_repairs = self._parse_with_repair(
                        initial_resp=rev_resp,
                        base_messages=rev_messages,
                        model_id=model_id,
                        cm=cm,
                        store=store,
                        record_fn=_record_llm_call,
                    )
                    json_repairs += rev_repairs
                    if revised_conclusion is None:
                        break
                    conclusion = revised_conclusion
                    verification = run_programmatic_verification(
                        conclusion=conclusion,
                        store=store,
                        case=case,
                        structural_errors=rev_struct_errs,
                    )
                    critic_review, critic_err, rev_critic_repairs = self._run_critic(
                        case=case,
                        evidence_text=packed.evidence_text,
                        conclusion=conclusion,
                        prog_warnings=verification.warnings,
                        model_id=model_id,
                        cm=cm,
                        record_fn=_record_llm_call,
                    )
                    json_repairs += rev_critic_repairs
                    verification = merge_with_critic_review(verification, critic_review, critic_err)

                self._observer.on_verification(verification)

            stage_timings.verification_and_critic_sec = time.perf_counter() - t_s4

            # Aggregate metrics
            total_prompt = sum(c.prompt_tokens for c in llm_calls)
            total_comp = sum(c.completion_tokens for c in llm_calls)
            total_tok = sum(c.total_tokens for c in llm_calls)
            reasoning_vals = [c.reasoning_tokens for c in llm_calls if c.reasoning_tokens is not None]
            cached_vals = [c.cached_tokens for c in llm_calls if c.cached_tokens is not None]
            tps_vals = [c.tokens_per_sec for c in llm_calls if c.tokens_per_sec is not None]
            max_ctx_tokens = max((c.context_tokens_used for c in llm_calls), default=0)
            max_ctx_ratio = max((c.context_utilization_ratio for c in llm_calls), default=0.0)

            unique_calls = sum(1 for t in tool_logs if t.status == "OK")
            dup_calls = sum(1 for t in tool_logs if t.is_repeat_call)
            cached_calls = sum(1 for t in tool_logs if t.cache_hit)

            # Determine final honest run status (never mark unverified output as fully completed/verified!)
            if conclusion is None:
                final_status = "error"
            elif timed_out:
                final_status = "timeout"
            elif context_limited:
                final_status = "limited_context"
            elif verification is not None and verification.overall_status != "verified":
                final_status = "incomplete_verification"
            elif budget_exhausted:
                final_status = "budget_exhausted_synthesized"
            else:
                final_status = "completed"

            contradictions = (
                len(verification.critic_review.issues)
                if verification and verification.critic_review
                else 0
            )

            return AgentRunResult(
                run_id=run_id,
                scenario_id=scenario_id,
                model_id=model_id,
                status=final_status,  # type: ignore[arg-type]
                research_plan=plan,
                conclusion=conclusion,
                verification=verification,
                iterations_completed=evidence_iterations,
                total_tool_calls=len(tool_logs),
                unique_tool_calls=unique_calls,
                duplicate_tool_calls=dup_calls,
                cached_tool_calls=cached_calls,
                documents_fetched_count=len(store.fetched_documents),
                evidence_snippets_count=len(store.snippets),
                json_repair_attempts=json_repairs,
                critic_revisions_count=critic_revisions,
                contradictions_detected_count=contradictions,
                total_prompt_tokens=total_prompt,
                total_completion_tokens=total_comp,
                total_tokens=total_tok,
                total_reasoning_tokens=sum(reasoning_vals) if reasoning_vals else None,
                total_cached_tokens=sum(cached_vals) if cached_vals else None,
                max_context_tokens=max_ctx_tokens,
                max_context_utilization_ratio=max_ctx_ratio,
                avg_tokens_per_sec=(sum(tps_vals) / len(tps_vals)) if tps_vals else None,
                total_elapsed_sec=time.perf_counter() - t_start,
                stage_timings=stage_timings,
                errors_count=errors_count + len(store.api_errors) + (1 if conclusion is None else 0),
                error_message="Не удалось получить валидный JSON заключения после исправлений." if conclusion is None else None,
                llm_calls=llm_calls,
                tool_calls=tool_logs,
                raw_model_responses=raw_responses,
            )

        except LLMConnectionError as exc:
            return AgentRunResult(
                run_id=run_id,
                scenario_id=scenario_id,
                model_id=model_id,
                status="error",
                research_plan=plan,
                iterations_completed=evidence_iterations,
                total_tool_calls=len(tool_logs),
                total_elapsed_sec=time.perf_counter() - t_start,
                stage_timings=stage_timings,
                errors_count=errors_count + 1,
                error_message=str(exc),
                llm_calls=llm_calls,
                tool_calls=tool_logs,
                raw_model_responses=raw_responses,
            )
        finally:
            if owns_dm:
                dailymed.close()
            if owns_pm:
                pubmed.close()
            if owns_cm:
                cm.close()

    @staticmethod
    def _maybe_steer_search_to_fetch(
        *,
        iteration: int,
        tool_name: str,
        store: EvidenceStore,
        remaining_iters: int,
        remaining_budget: int,
        consecutive_pm_searches: int,
        consecutive_dm_searches: int,
    ) -> Any:
        """Prevent repeated searches from crowding out document fetches (get_drug_label / get_research)."""
        from pharma_agent.tools import ToolOutcome

        if tool_name not in ("search_drug", "search_research"):
            return None

        pending = store.pending_search_candidates()
        if tool_name == "search_research":
            pm_pending = [c for c in pending if c.source_type == "PubMed"]
            if not pm_pending:
                return None
            fetched_pm_count = sum(1 for d in store.fetched_documents.values() if d.source_type == "PubMed")
            should_steer = (
                (fetched_pm_count == 0 and consecutive_pm_searches >= 1)
                or remaining_iters <= 2
                or remaining_budget <= 3
            )
            if not should_steer:
                return None
            suggestions = [
                {
                    "tool": "get_research",
                    "id": c.source_id,
                    "title": c.title[:100],
                    "pub_types": c.pub_types,
                }
                for c in pm_pending[:3]
            ]
            msg = (
                "Search skipped to prioritize reading already-found PubMed abstracts before budget runs out. "
                f"Call get_research(id='{pm_pending[0].source_id}') now."
            )
        else:
            dm_pending = [c for c in pending if c.source_type == "DailyMed"]
            if not dm_pending:
                return None
            should_steer = (
                consecutive_dm_searches >= 2
                or remaining_iters <= 2
                or remaining_budget <= 3
            )
            if not should_steer:
                return None
            suggestions = [
                {
                    "tool": "get_drug_label",
                    "id": c.source_id,
                    "title": c.title[:100],
                }
                for c in dm_pending[:3]
            ]
            msg = (
                "Search skipped to prioritize loading already-found DailyMed labels before budget runs out. "
                f"Call get_drug_label(id='{dm_pending[0].source_id}') now."
            )

        payload = {
            "status": "fetch_pending_documents_first",
            "message": msg,
            "recommended_fetches": suggestions,
        }
        return ToolOutcome(
            content=json.dumps(payload, ensure_ascii=False),
            log=ToolCallLog(
                stage="evidence_collection",
                iteration=iteration,
                tool_name=tool_name,
                arguments={"steered_to_fetch": True},
                status="BUDGET_SKIPPED",
                error_message=msg,
            ),
        )

    def _compute_repair_char_budget(self, cm: ContextManager, base_messages: list[dict[str, Any]], overhead_tokens: int = 1200) -> int | None:
        base_tokens = cm.count_messages_tokens(base_messages)
        remaining_tokens = cm.available_input_budget - base_tokens - overhead_tokens
        if remaining_tokens <= 200:
            return 800
        # Conservative ~2.2 chars/token to fit mixed Cyrillic+English JSON safely without cutting arbitrarily at 3500
        return max(1200, int(remaining_tokens * 2.2))

    def _parse_small_model_with_fallback(
        self,
        *,
        initial_resp: LLMCallResponse,
        base_messages: list[dict[str, Any]],
        model_cls: type[BaseModel],
        schema_name: str,
        schema_guide: str,
        stage: Any,
        model_id: str,
        cm: ContextManager,
        record_fn: Any,
        base_max_tokens: int,
        base_reasoning: ReasoningMode,
    ) -> tuple[Any | None, int]:
        """Parse Planning or Critic JSON with non-identical recovery on empty/length/validation failures."""
        current_resp = initial_resp
        repairs = 0
        seen_signatures = {
            _request_signature(
                base_messages,
                current_resp.max_tokens_requested or base_max_tokens,
                bool((current_resp.request_params or {}).get("response_format_type")),
                base_reasoning,
            )
        }
        max_attempts = min(1, self._config.max_json_repairs)

        for attempt in range(max_attempts + 1):
            raw = current_resp.content or ""
            is_empty = not raw.strip()
            if not is_empty:
                try:
                    parsed = parse_strict_model(raw, model_cls)
                    return parsed, repairs
                except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                    err_msg = str(exc)
            else:
                err_msg = f"Empty content returned (finish_reason={current_resp.finish_reason})."

            if attempt >= max_attempts:
                break

            repairs += 1
            if is_empty or current_resp.finish_reason == "length":
                fallback_reasoning: ReasoningMode = "off"
                fallback_schema = False
                fallback_max_tok = min(max(base_max_tokens * 2, 1536), self._config.llm_max_tokens_synthesis)
                retry_msgs = list(base_messages) + [
                    {
                        "role": "user",
                        "content": build_empty_or_length_fallback_prompt(
                            schema_name=schema_name,
                            schema_guide=schema_guide,
                            was_empty=is_empty,
                            finish_reason=current_resp.finish_reason,
                        ),
                    }
                ]
            else:
                fallback_reasoning = "off" if base_reasoning == "auto" else base_reasoning
                fallback_schema = False
                fallback_max_tok = base_max_tokens
                max_chars = self._compute_repair_char_budget(cm, base_messages)
                retry_msgs = list(base_messages) + [
                    {"role": "assistant", "content": raw},
                    {
                        "role": "user",
                        "content": build_json_repair_prompt(
                            raw_invalid=raw,
                            validation_error=err_msg,
                            schema_guide=schema_guide,
                            max_raw_chars=max_chars,
                        ),
                    },
                ]

            sig = _request_signature(retry_msgs, fallback_max_tok, fallback_schema, fallback_reasoning)
            if sig in seen_signatures:
                break
            seen_signatures.add(sig)

            ctx = cm.measure_request(retry_msgs)
            current_resp = self._llm.chat_completion(
                messages=retry_msgs,
                model_id=model_id,
                response_schema=build_json_schema_for(model_cls),
                schema_name=schema_name,
                reasoning_mode=fallback_reasoning,
                max_tokens=fallback_max_tok,
                use_json_schema=fallback_schema,
            )
            self._observer.on_llm_step(stage, repairs + 1, max_attempts + 1, current_resp, ctx)
            record_fn(stage, repairs + 1, current_resp, ctx)

        return None, repairs

    def _parse_with_repair(
        self,
        *,
        initial_resp: LLMCallResponse,
        base_messages: list[dict[str, Any]],
        model_id: str,
        cm: ContextManager,
        store: EvidenceStore,
        record_fn: Any,
    ) -> tuple[ClinicalConclusion | None, list[str], int]:
        """Parse CompactConclusionDraft/ClinicalConclusion with separated failure-mode recovery."""
        current_resp = initial_resp
        repairs = 0
        last_err = ""
        synth_max_tok = self._config.max_tokens_for_stage("synthesis")
        synth_reasoning = self._config.reasoning_for_stage("synthesis")
        seen_signatures = {
            _request_signature(
                base_messages,
                current_resp.max_tokens_requested or synth_max_tok,
                bool((current_resp.request_params or {}).get("response_format_type")),
                synth_reasoning,
            )
        }

        for attempt in range(self._config.max_json_repairs + 1):
            current_raw = current_resp.content or ""
            is_empty = not current_raw.strip()

            if not is_empty:
                try:
                    parsed, _nonexistent_ev = parse_conclusion_payload(current_raw, store)
                    return parsed, [], repairs
                except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                    last_err = str(exc)
            else:
                last_err = f"Модель вернула пустой ответ (finish_reason={current_resp.finish_reason})."

            if attempt >= self._config.max_json_repairs:
                break

            repairs += 1

            # Distinct strategies depending on WHY the previous response failed:
            if is_empty or current_resp.finish_reason == "length":
                # Empty content and/or finish_reason=length: NEVER repeat identical json_schema/thinking call
                next_use_schema = False
                next_reasoning: ReasoningMode = "off"
                next_max_tokens = min(max(synth_max_tok, 4096), self._config.llm_context_size // 4)
                repair_messages = list(base_messages) + [
                    {
                        "role": "user",
                        "content": build_empty_or_length_fallback_prompt(
                            schema_name="compact_conclusion_draft",
                            schema_guide=COMPACT_CONCLUSION_SCHEMA_TEXT,
                            was_empty=is_empty,
                            finish_reason=current_resp.finish_reason,
                        ),
                    }
                ]
            else:
                # Syntax error or Pydantic schema validation mismatch: pass FULL raw output (budget-checked)
                next_use_schema = False
                next_reasoning = "off" if synth_reasoning == "auto" else synth_reasoning
                next_max_tokens = self._config.max_tokens_for_stage("json_repair")
                max_chars = self._compute_repair_char_budget(cm, base_messages)
                repair_messages = list(base_messages) + [
                    {"role": "assistant", "content": current_raw},
                    {
                        "role": "user",
                        "content": build_json_repair_prompt(
                            raw_invalid=current_raw,
                            validation_error=last_err,
                            schema_guide=COMPACT_CONCLUSION_SCHEMA_TEXT,
                            max_raw_chars=max_chars,
                        ),
                    },
                ]

            sig = _request_signature(repair_messages, next_max_tokens, next_use_schema, next_reasoning)
            if sig in seen_signatures:
                break
            seen_signatures.add(sig)

            ctx = cm.measure_request(repair_messages)
            current_resp = self._llm.chat_completion(
                messages=repair_messages,
                model_id=model_id,
                response_schema=build_json_schema_for(CompactConclusionDraft),
                schema_name="compact_conclusion_draft",
                reasoning_mode=next_reasoning,
                max_tokens=next_max_tokens,
                use_json_schema=next_use_schema,
            )
            self._observer.on_llm_step("json_repair", repairs, self._config.max_json_repairs, current_resp, ctx)
            record_fn("json_repair", repairs, current_resp, ctx)

        return None, [f"Сбой валидации JSON заключения: {last_err}"], repairs

    def _run_critic(
        self,
        *,
        case: PatientCaseInput,
        evidence_text: str,
        conclusion: ClinicalConclusion,
        prog_warnings: list[str],
        model_id: str,
        cm: ContextManager,
        record_fn: Any,
    ) -> tuple[CriticReview | None, str | None, int]:
        critic_messages = [
            {"role": "system", "content": CRITIC_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": build_critic_user_prompt(case, evidence_text, conclusion, prog_warnings),
            },
        ]
        ctx = cm.measure_request(critic_messages)
        critic_max_tok = self._config.max_tokens_for_stage("critic")
        critic_reasoning = self._config.reasoning_for_stage("critic")
        try:
            resp = self._llm.chat_completion(
                messages=critic_messages,
                model_id=model_id,
                response_schema=build_json_schema_for(CriticReview),
                schema_name="critic_review",
                reasoning_mode=critic_reasoning,
                max_tokens=critic_max_tok,
            )
            self._observer.on_llm_step("critic", 1, 1, resp, ctx)
            record_fn("critic", 1, resp, ctx)
            review, repairs = self._parse_small_model_with_fallback(
                initial_resp=resp,
                base_messages=critic_messages,
                model_cls=CriticReview,
                schema_name="critic_review",
                schema_guide=CRITIC_REVIEW_SCHEMA_TEXT,
                stage="critic",
                model_id=model_id,
                cm=cm,
                record_fn=record_fn,
                base_max_tokens=critic_max_tok,
                base_reasoning=critic_reasoning,
            )
            if review is None:
                return None, f"Не удалось распарсить CriticReview (finish_reason={resp.finish_reason})", repairs
            return review, None, repairs
        except Exception as exc:
            return None, str(exc), 0
