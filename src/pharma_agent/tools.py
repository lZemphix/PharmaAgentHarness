"""Tool schemas, argument normalization, deduplication, caching, and budget enforcement."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from pharma_agent.clients.dailymed import DailyMedClient, MedicalAPIError
from pharma_agent.clients.pubmed import PubMedClient, score_publication_types
from pharma_agent.evidence_store import (
    EvidenceStore,
    FetchedDocumentRecord,
    SearchResultRecord,
)
from pharma_agent.models import (
    GetDrugLabelArgs,
    GetLabelSectionArgs,
    GetResearchArgs,
    PatientCaseInput,
    SearchDrugArgs,
    SearchResearchArgs,
    ToolCallLog,
)
from pharma_agent.security import (
    QuerySanitizationError,
    SecurityPolicyError,
    sanitize_external_text,
    sanitize_medical_query,
    validate_pmid,
    validate_uuid_setid,
)

OPENAI_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_drug",
            "description": "Search FDA DailyMed official drug labels by English generic or brand name. Returns SETIDs and titles.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "English drug name only (e.g. 'warfarin', 'ibuprofen'). No dosages or patient info.",
                    }
                },
                "required": ["name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_drug_label",
            "description": "Fetch DailyMed drug label overview by SETID: active ingredients, available sections, and key clinical summaries.",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {
                        "type": "string",
                        "description": "DailyMed SETID UUID returned by search_drug.",
                    }
                },
                "required": ["id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_label_section",
            "description": "Fetch a specific clinical section from a DailyMed label by SETID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {
                        "type": "string",
                        "description": "DailyMed SETID UUID.",
                    },
                    "section": {
                        "type": "string",
                        "description": "Section name or LOINC code: boxed_warning, contraindications, warnings_and_precautions, drug_interactions, adverse_reactions, dosage_and_administration, use_in_specific_populations.",
                    },
                },
                "required": ["id", "section"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_research",
            "description": "Search PubMed articles using concise English drug names and medical terms. Returns PMIDs, study types, and titles.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Concise English PubMed query (e.g. 'warfarin ibuprofen bleeding'). No patient demographics.",
                    }
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_research",
            "description": "Fetch PubMed article metadata, study type, and abstract by PMID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {
                        "type": "string",
                        "description": "Numeric PubMed PMID returned by search_research.",
                    }
                },
                "required": ["id"],
                "additionalProperties": False,
            },
        },
    },
]

_SECTION_PRIORITY: dict[str, int] = {
    "boxed_warning": 95,
    "contraindications": 92,
    "drug_interactions": 90,
    "warnings_and_precautions": 86,
    "warnings": 84,
    "precautions": 80,
    "dosage_and_administration": 72,
    "use_in_specific_populations": 70,
    "adverse_reactions": 65,
    "clinical_pharmacology": 60,
}


def truncate_with_notice(text: str, max_chars: int, label: str) -> tuple[str, bool]:
    """Limit tool payload text size while explicitly notifying if medical text was omitted."""
    if len(text) <= max_chars:
        return text, False
    notice = (
        f"\n\n[TRUNCATED: Displayed {max_chars} of {len(text)} chars in {label}. "
        f"Medically significant text beyond this limit was omitted from tool output; "
        f"full text is retained in EvidenceStore or inspectable via get_label_section.]"
    )
    budget = max(200, max_chars - len(notice))
    cut = text[:budget].rstrip()
    return cut + notice, True


def normalize_tool_args_for_dedup(tool_name: str, args: dict[str, str]) -> dict[str, str]:
    """Normalize arguments so semantically identical calls deduplicate reliably."""
    normalized: dict[str, str] = {}
    for k, v in args.items():
        val = re.sub(r"\s+", " ", str(v)).strip().lower()
        if k == "query":
            # Sort space-separated tokens only? Keep token order if boolean operators exist, strip extra punctuation
            val = re.sub(r"[,;]+", " ", val)
            val = re.sub(r"\s+", " ", val).strip()
        elif k == "section":
            val = re.sub(r"[^a-z0-9]+", "_", val).strip("_")
        normalized[k] = val
    return normalized


@dataclass
class ToolOutcome:
    """Result of executing a single tool call."""

    content: str
    log: ToolCallLog


class ToolExecutor:
    """Dispatches and enforces security, dedup, session cache, and call budgets on the 5 tools."""

    def __init__(
        self,
        dailymed: DailyMedClient,
        pubmed: PubMedClient,
        evidence_store: EvidenceStore,
        patient_case: PatientCaseInput | None = None,
        max_output_chars: int = 5500,
        max_total_tool_calls: int = 14,
    ) -> None:
        self._dailymed = dailymed
        self._pubmed = pubmed
        self._store = evidence_store
        self._patient_case = patient_case
        self._max_output_chars = max_output_chars
        self._max_total_tool_calls = max_total_tool_calls
        self._executed_count = 0
        self._seen_calls: dict[tuple[str, str], tuple[str, list[str]]] = {}

    @property
    def executed_count(self) -> int:
        return self._executed_count

    @property
    def remaining_budget(self) -> int:
        return max(0, self._max_total_tool_calls - self._executed_count)

    def execute(
        self,
        iteration: int,
        tool_name: str,
        raw_arguments: str | dict[str, Any],
        stage: str = "evidence_collection",
    ) -> ToolOutcome:
        t0 = time.perf_counter()

        if self._executed_count >= self._max_total_tool_calls:
            msg = (
                f"Tool call budget exhausted ({self._max_total_tool_calls} calls). "
                "Stop calling tools and proceed with available evidence."
            )
            return ToolOutcome(
                content=json.dumps({"status": "budget_exhausted", "message": msg}, ensure_ascii=False),
                log=ToolCallLog(
                    stage=stage,
                    iteration=iteration,
                    tool_name=tool_name,
                    arguments={},
                    status="BUDGET_SKIPPED",
                    tool_latency_ms=(time.perf_counter() - t0) * 1000.0,
                    error_message=msg,
                ),
            )

        if isinstance(raw_arguments, dict):
            parsed_raw = raw_arguments
        else:
            try:
                parsed_raw = json.loads(raw_arguments or "{}")
                if not isinstance(parsed_raw, dict):
                    raise ValueError("Arguments must be a JSON object.")
            except Exception as exc:
                err_msg = f"Invalid JSON arguments for {tool_name}: {exc}"
                return ToolOutcome(
                    content=json.dumps({"error": err_msg, "status": "invalid_args"}, ensure_ascii=False),
                    log=ToolCallLog(
                        stage=stage,
                        iteration=iteration,
                        tool_name=tool_name,
                        arguments={"raw": str(raw_arguments)[:120]},
                        status="INVALID_ARGS",
                        tool_latency_ms=(time.perf_counter() - t0) * 1000.0,
                        error_message=err_msg,
                    ),
                )

        try:
            validated_args = self._validate_args(tool_name, parsed_raw)
        except (ValidationError, ValueError) as exc:
            err_msg = f"Invalid arguments for '{tool_name}': {exc}"
            return ToolOutcome(
                content=json.dumps({"error": err_msg, "status": "invalid_args"}, ensure_ascii=False),
                log=ToolCallLog(
                    stage=stage,
                    iteration=iteration,
                    tool_name=tool_name,
                    arguments={},
                    status="INVALID_ARGS",
                    tool_latency_ms=(time.perf_counter() - t0) * 1000.0,
                    error_message=err_msg,
                ),
            )

        try:
            sanitized_args = self._sanitize_args(tool_name, validated_args)
        except (QuerySanitizationError, SecurityPolicyError) as exc:
            err_msg = str(exc)
            return ToolOutcome(
                content=json.dumps({"error": err_msg, "status": "blocked_security"}, ensure_ascii=False),
                log=ToolCallLog(
                    stage=stage,
                    iteration=iteration,
                    tool_name=tool_name,
                    arguments={"blocked": True},
                    status="BLOCKED_SECURITY",
                    tool_latency_ms=(time.perf_counter() - t0) * 1000.0,
                    error_message=err_msg,
                ),
            )

        norm_args = normalize_tool_args_for_dedup(tool_name, sanitized_args)
        dedup_key = (tool_name, json.dumps(norm_args, sort_keys=True))

        # Check duplicate / already-fetched document protection
        if dedup_key in self._seen_calls:
            _, prev_docs = self._seen_calls[dedup_key]
            msg = (
                "Duplicate tool call skipped: normalized identical query already executed and stored in EvidenceStore. "
                "Do not repeat the same call; query a missing section/drug or conclude evidence gathering."
            )
            return ToolOutcome(
                content=json.dumps({"status": "duplicate_skipped", "message": msg, "cached_docs": prev_docs}, ensure_ascii=False),
                log=ToolCallLog(
                    stage=stage,
                    iteration=iteration,
                    tool_name=tool_name,
                    arguments=sanitized_args,
                    status="DUPLICATE_SKIPPED",
                    found_documents=prev_docs,
                    cache_hit=True,
                    is_repeat_call=True,
                    tool_latency_ms=(time.perf_counter() - t0) * 1000.0,
                ),
            )

        # Avoid re-fetching the exact same document ID via get_drug_label / get_research if already fetched
        if tool_name in ("get_drug_label", "get_research"):
            doc_id = sanitized_args["id"]
            if self._store.is_source_fetched(doc_id):
                existing_doc = self._store.fetched_documents[doc_id]
                msg = (
                    f"Document {doc_id} ({existing_doc.title}) is already fetched in EvidenceStore. "
                    + (
                        f"Available sections: {', '.join(existing_doc.available_sections[:15])}. Use get_label_section to inspect specific sections."
                        if tool_name == "get_drug_label"
                        else "Use the already retrieved abstract."
                    )
                )
                return ToolOutcome(
                    content=json.dumps({"status": "already_fetched", "message": msg}, ensure_ascii=False),
                    log=ToolCallLog(
                        stage=stage,
                        iteration=iteration,
                        tool_name=tool_name,
                        arguments=sanitized_args,
                        status="CACHED",
                        found_documents=[f"{existing_doc.source_type}:{doc_id}"],
                        cache_hit=True,
                        is_repeat_call=True,
                        tool_latency_ms=(time.perf_counter() - t0) * 1000.0,
                    ),
                )

        self._executed_count += 1
        try:
            content, found_docs = self._dispatch(tool_name, sanitized_args)
            self._seen_calls[dedup_key] = (content, found_docs)
            return ToolOutcome(
                content=content,
                log=ToolCallLog(
                    stage=stage,
                    iteration=iteration,
                    tool_name=tool_name,
                    arguments=sanitized_args,
                    status="OK",
                    found_documents=found_docs,
                    response_chars=len(content),
                    tool_latency_ms=(time.perf_counter() - t0) * 1000.0,
                ),
            )
        except MedicalAPIError as exc:
            err_msg = str(exc)
            self._store.register_api_error(f"{exc.source}: {err_msg}")
            payload = {
                "error": err_msg,
                "source": exc.source,
                "status": "api_unavailable" if exc.retryable else "not_found",
                "retryable": exc.retryable,
            }
            return ToolOutcome(
                content=json.dumps(payload, ensure_ascii=False),
                log=ToolCallLog(
                    stage=stage,
                    iteration=iteration,
                    tool_name=tool_name,
                    arguments=sanitized_args,
                    status="ERROR",
                    tool_latency_ms=(time.perf_counter() - t0) * 1000.0,
                    error_message=err_msg,
                ),
            )
        except Exception as exc:
            err_msg = f"Unexpected tool execution error: {exc}"
            self._store.register_api_error(err_msg)
            return ToolOutcome(
                content=json.dumps({"error": err_msg, "status": "error"}, ensure_ascii=False),
                log=ToolCallLog(
                    stage=stage,
                    iteration=iteration,
                    tool_name=tool_name,
                    arguments=sanitized_args,
                    status="ERROR",
                    tool_latency_ms=(time.perf_counter() - t0) * 1000.0,
                    error_message=err_msg,
                ),
            )

    def _validate_args(self, tool_name: str, raw: dict[str, Any]) -> Any:
        if tool_name == "search_drug":
            return SearchDrugArgs(**raw)
        if tool_name == "get_drug_label":
            return GetDrugLabelArgs(**raw)
        if tool_name == "get_label_section":
            return GetLabelSectionArgs(**raw)
        if tool_name == "search_research":
            return SearchResearchArgs(**raw)
        if tool_name == "get_research":
            return GetResearchArgs(**raw)
        raise ValueError(f"Unknown tool '{tool_name}'.")

    def _sanitize_args(self, tool_name: str, args: Any) -> dict[str, str]:
        if tool_name == "search_drug":
            return {"name": sanitize_medical_query(args.name, self._patient_case, max_length=120)}
        if tool_name == "get_drug_label":
            return {"id": validate_uuid_setid(args.id)}
        if tool_name == "get_label_section":
            return {
                "id": validate_uuid_setid(args.id),
                "section": sanitize_medical_query(args.section, self._patient_case, max_length=80),
            }
        if tool_name == "search_research":
            return {"query": sanitize_medical_query(args.query, self._patient_case, max_length=150)}
        if tool_name == "get_research":
            return {"id": validate_pmid(args.id)}
        raise ValueError(f"Unknown tool '{tool_name}'.")

    def _dispatch(self, tool_name: str, args: dict[str, str]) -> tuple[str, list[str]]:
        if tool_name == "search_drug":
            res = self._dailymed.search_drug(args["name"], limit=5)
            items = res.get("results", [])
            self._store.add_search_results(
                [
                    SearchResultRecord(
                        source_type="DailyMed",
                        source_id=x["setid"],
                        title=x["title"],
                        url=x["url"],
                        query=args["name"],
                        tool_name="search_drug",
                        published_or_updated_at=x.get("published_date", ""),
                    )
                    for x in items
                ]
            )
            found = [f"SETID:{x['setid']} ({x['title'][:45]})" for x in items]
            if items:
                res["next_step_hint"] = (
                    f"Fetch full label with get_drug_label(id='{items[0]['setid']}') before repeating searches."
                )
            body = json.dumps(res, ensure_ascii=False, indent=2)
            bounded, _ = truncate_with_notice(body, self._max_output_chars, f"search_drug({args['name']})")
            return sanitize_external_text(bounded, "DailyMed", f"search:{args['name']}"), found

        if tool_name == "get_drug_label":
            label = self._dailymed.get_drug_label(args["id"])
            full_sections_text = "\n\n".join(
                f"## {s.title} [{s.key}]\n{s.text}" for s in label.sections
            )
            self._store.add_fetched_document(
                FetchedDocumentRecord(
                    source_type="DailyMed",
                    source_id=label.setid,
                    title=label.title,
                    url=label.url,
                    published_or_updated_at=label.effective_date,
                    retrieved_at="",
                    tool_name="get_drug_label",
                    raw_full_text=full_sections_text,
                    active_ingredients=label.active_ingredients,
                    generic_names=label.generic_names,
                    available_sections=[s.key for s in label.sections],
                )
            )
            if label.active_ingredients:
                self._store.add_snippet(
                    source_type="DailyMed",
                    source_id=label.setid,
                    document_title=label.title,
                    url=label.url,
                    section_name="active_ingredients",
                    original_text="Active Ingredients: " + "; ".join(label.active_ingredients),
                    published_or_updated_at=label.effective_date,
                    tool_name="get_drug_label",
                    priority_score=96,
                )

            section_list = [f"{s.key} (LOINC {s.loinc_code or 'n/a'}): {s.title}" for s in label.sections]
            priority_keys = ("boxed_warning", "contraindications", "drug_interactions", "warnings_and_precautions")
            snippets_preview: list[str] = []
            for key in priority_keys:
                for sec in label.sections:
                    if sec.key == key:
                        snip_obj = self._store.add_snippet(
                            source_type="DailyMed",
                            source_id=label.setid,
                            document_title=label.title,
                            url=label.url,
                            section_name=sec.key,
                            original_text=sec.text,
                            published_or_updated_at=label.effective_date,
                            tool_name="get_drug_label",
                            priority_score=_SECTION_PRIORITY.get(sec.key, 75),
                        )
                        sec_snip, _ = truncate_with_notice(sec.text, 900, f"{label.setid}:{sec.key}")
                        snippets_preview.append(f"## {sec.title} [{sec.key} | {snip_obj.evidence_id}]\n{sec_snip}")
                        break

            header_lines = [
                f"SETID: {label.setid}",
                f"URL: {label.url}",
                f"Title: {label.title}",
                f"Effective Date: {label.effective_date or 'N/A'}",
                f"Generic Names: {', '.join(label.generic_names) or 'N/A'}",
                f"Active Ingredients: {', '.join(label.active_ingredients) or 'N/A'}",
                f"Available Sections ({len(section_list)}): " + "; ".join(section_list[:20]),
                "Note: Full sections are stored in EvidenceStore; use get_label_section(id, section) to inspect specific sections.",
            ]
            full_text = "\n".join(header_lines)
            if snippets_preview:
                full_text += "\n\n" + "\n\n".join(snippets_preview)

            bounded, _ = truncate_with_notice(
                full_text, self._max_output_chars, f"DailyMed label {label.setid}"
            )
            return (
                sanitize_external_text(bounded, "DailyMed", label.setid),
                [f"SETID:{label.setid} ({label.title[:45]})"],
            )

        if tool_name == "get_label_section":
            label, sec = self._dailymed.find_label_section(args["id"], args["section"])
            full_sections_text = "\n\n".join(
                f"## {s.title} [{s.key}]\n{s.text}" for s in label.sections
            )
            self._store.add_fetched_document(
                FetchedDocumentRecord(
                    source_type="DailyMed",
                    source_id=label.setid,
                    title=label.title,
                    url=label.url,
                    published_or_updated_at=label.effective_date,
                    retrieved_at="",
                    tool_name="get_label_section",
                    raw_full_text=full_sections_text,
                    active_ingredients=label.active_ingredients,
                    generic_names=label.generic_names,
                    available_sections=[s.key for s in label.sections],
                )
            )
            if sec is None:
                available = [s.key for s in label.sections]
                msg = (
                    f"Section '{args['section']}' not found in SETID {label.setid}. "
                    f"Available sections: {', '.join(available)}"
                )
                return sanitize_external_text(msg, "DailyMed", label.setid), [f"SETID:{label.setid}"]

            snip = self._store.add_snippet(
                source_type="DailyMed",
                source_id=label.setid,
                document_title=label.title,
                url=label.url,
                section_name=sec.key,
                original_text=sec.text,
                published_or_updated_at=label.effective_date,
                tool_name="get_label_section",
                priority_score=_SECTION_PRIORITY.get(sec.key, 75),
            )
            raw_text = (
                f"EvidenceID: {snip.evidence_id}\n"
                f"SETID: {label.setid}\n"
                f"URL: {label.url}\n"
                f"Drug: {label.title}\n"
                f"Active Ingredients: {', '.join(label.active_ingredients) or 'N/A'}\n"
                f"Section: {sec.title} (key={sec.key}, LOINC={sec.loinc_code or 'n/a'})\n\n"
                f"{sec.text}"
            )
            bounded, _ = truncate_with_notice(
                raw_text, self._max_output_chars, f"DailyMed {label.setid} section {sec.key}"
            )
            return (
                sanitize_external_text(bounded, "DailyMed", f"{label.setid}:{sec.key}"),
                [f"SETID:{label.setid}:{sec.key} ({snip.evidence_id})"],
            )

        if tool_name == "search_research":
            res = self._pubmed.search_research(args["query"], limit=5)
            items = res.get("results", [])
            self._store.add_search_results(
                [
                    SearchResultRecord(
                        source_type="PubMed",
                        source_id=x["pmid"],
                        title=x["title"],
                        url=x["url"],
                        query=args["query"],
                        tool_name="search_research",
                        published_or_updated_at=x.get("pub_date", ""),
                        pub_types=x.get("pub_types", []),
                    )
                    for x in items
                ]
            )
            found = [f"PMID:{x['pmid']} [{x.get('evidence_level', '')}]" for x in items]
            if items:
                res["next_step_hint"] = (
                    f"Fetch top article abstract with get_research(id='{items[0]['pmid']}') before running another search_research."
                )
            body = json.dumps(res, ensure_ascii=False, indent=2)
            bounded, _ = truncate_with_notice(body, self._max_output_chars, f"search_research({args['query']})")
            return sanitize_external_text(bounded, "PubMed", f"search:{args['query']}"), found

        if tool_name == "get_research":
            art = self._pubmed.get_research(args["id"])
            ev_score, ev_label = score_publication_types(art.publication_types)
            raw_full = (
                f"Title: {art.title}\n"
                f"Journal: {art.journal} ({art.pub_date})\n"
                f"Publication Types: {', '.join(art.publication_types) or 'N/A'} ({ev_label})\n"
                f"DOI: {art.doi or 'N/A'}\n"
                f"MeSH Terms: {', '.join(art.mesh_terms) or 'N/A'}\n\n"
                f"Abstract:\n{art.abstract or 'No abstract available.'}"
            )
            self._store.add_fetched_document(
                FetchedDocumentRecord(
                    source_type="PubMed",
                    source_id=art.pmid,
                    title=art.title,
                    url=art.url,
                    published_or_updated_at=art.pub_date,
                    retrieved_at="",
                    tool_name="get_research",
                    raw_full_text=raw_full,
                    pub_types=art.publication_types,
                    doi=art.doi,
                )
            )
            snip = self._store.add_snippet(
                source_type="PubMed",
                source_id=art.pmid,
                document_title=art.title,
                url=art.url,
                section_name=f"Abstract ({ev_label})",
                original_text=raw_full,
                published_or_updated_at=art.pub_date,
                tool_name="get_research",
                priority_score=ev_score,
            )
            raw_text = f"EvidenceID: {snip.evidence_id}\nPMID: {art.pmid}\nURL: {art.url}\n{raw_full}"
            bounded, _ = truncate_with_notice(raw_text, self._max_output_chars, f"PubMed PMID {art.pmid}")
            return (
                sanitize_external_text(bounded, "PubMed", f"PMID:{art.pmid}"),
                [f"PMID:{art.pmid} ({snip.evidence_id})"],
            )

        raise ValueError(f"Unhandled tool '{tool_name}'")
