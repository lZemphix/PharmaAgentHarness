"""Session EvidenceStore separating search hits, fetched documents, and extracted fragments."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal

SourceType = Literal["DailyMed", "PubMed"]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def normalize_quote_text(text: str) -> str:
    """Normalize whitespace, line breaks, and typographic punctuation for quote verification."""
    replacements = {
        "\u00a0": " ",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u2026": "...",
    }
    out = text
    for src, dst in replacements.items():
        out = out.replace(src, dst)
    out = re.sub(r"\s+", " ", out).strip().lower()
    return out


def match_quote_in_text(quote: str, document_text: str) -> bool:
    """Verify whether a quote (possibly containing '...' ellipses) exists sequentially in original text."""
    q_norm = normalize_quote_text(quote)
    doc_norm = normalize_quote_text(document_text)
    if not q_norm or not doc_norm:
        return False

    # Split by ellipsis markers and check ordered occurrence of every non-empty fragment
    parts = [p.strip() for p in re.split(r"\.\.\.+", q_norm) if p.strip()]
    if not parts:
        return False

    cursor = 0
    for part in parts:
        idx = doc_norm.find(part, cursor)
        if idx == -1:
            return False
        cursor = idx + len(part)
    return True


@dataclass
class SearchResultRecord:
    """Metadata returned by search_drug or search_research (NOT proof of medical claims)."""

    source_type: SourceType
    source_id: str
    title: str
    url: str
    query: str
    tool_name: str
    retrieved_at: str = field(default_factory=utc_now_iso)
    published_or_updated_at: str = ""
    pub_types: list[str] = field(default_factory=list)


@dataclass
class FetchedDocumentRecord:
    """Full retrieved document stored outside the LLM context."""

    source_type: SourceType
    source_id: str
    title: str
    url: str
    published_or_updated_at: str
    retrieved_at: str
    tool_name: str
    raw_full_text: str
    active_ingredients: list[str] = field(default_factory=list)
    generic_names: list[str] = field(default_factory=list)
    available_sections: list[str] = field(default_factory=list)
    pub_types: list[str] = field(default_factory=list)
    doi: str = ""


@dataclass
class EvidenceSnippet:
    """Curated evidence fragment passed into Stage 3 synthesis and Stage 4 verification."""

    evidence_id: str
    source_type: SourceType
    source_id: str
    document_title: str
    url: str
    section_name: str
    original_text: str
    published_or_updated_at: str
    retrieved_at: str
    tool_name: str
    priority_score: int = 50
    content_hash: str = ""

    def __post_init__(self) -> None:
        if not self.content_hash:
            digest = hashlib.sha256(
                f"{self.source_id}|{self.section_name}|{normalize_quote_text(self.original_text)}".encode(
                    "utf-8"
                )
            ).hexdigest()[:16]
            self.content_hash = digest


class EvidenceStore:
    """Central session repository of search hits, full documents, and extracted fragments."""

    def __init__(self) -> None:
        self.search_results: dict[str, SearchResultRecord] = {}
        self.fetched_documents: dict[str, FetchedDocumentRecord] = {}
        self.snippets: list[EvidenceSnippet] = []
        self._snippet_hashes: set[str] = set()
        self._counter = 0
        self.api_errors: list[str] = []

    def add_search_results(self, records: list[SearchResultRecord]) -> None:
        for rec in records:
            sid = rec.source_id.strip().lower() if rec.source_type == "DailyMed" else rec.source_id.strip()
            rec.source_id = sid
            self.search_results[sid] = rec

    def add_fetched_document(self, doc: FetchedDocumentRecord) -> FetchedDocumentRecord:
        sid = doc.source_id.strip().lower() if doc.source_type == "DailyMed" else doc.source_id.strip()
        doc.source_id = sid
        if sid in self.fetched_documents:
            existing = self.fetched_documents[sid]
            if len(doc.raw_full_text) > len(existing.raw_full_text):
                self.fetched_documents[sid] = doc
            return self.fetched_documents[sid]
        self.fetched_documents[sid] = doc
        return doc

    def add_snippet(
        self,
        source_type: SourceType,
        source_id: str,
        document_title: str,
        url: str,
        section_name: str,
        original_text: str,
        published_or_updated_at: str,
        tool_name: str,
        priority_score: int = 50,
    ) -> EvidenceSnippet:
        sid = source_id.strip().lower() if source_type == "DailyMed" else source_id.strip()
        temp = EvidenceSnippet(
            evidence_id="PENDING",
            source_type=source_type,
            source_id=sid,
            document_title=document_title,
            url=url,
            section_name=section_name,
            original_text=original_text,
            published_or_updated_at=published_or_updated_at,
            retrieved_at=utc_now_iso(),
            tool_name=tool_name,
            priority_score=priority_score,
        )
        for existing in self.snippets:
            if existing.content_hash == temp.content_hash:
                return existing

        self._counter += 1
        temp.evidence_id = f"EV-{self._counter:03d}"
        self.snippets.append(temp)
        self._snippet_hashes.add(temp.content_hash)
        return temp

    def register_api_error(self, message: str) -> None:
        self.api_errors.append(message)

    def get_document_corpus(self, source_id: str) -> str:
        """Return full searchable text belonging to a specific fetched source_id."""
        sid = source_id.strip().lower() if "-" in source_id else source_id.strip()
        parts: list[str] = []
        doc = self.fetched_documents.get(sid)
        if doc is not None:
            parts.append(doc.title)
            if doc.active_ingredients:
                parts.append("Active Ingredients: " + ", ".join(doc.active_ingredients))
            if doc.generic_names:
                parts.append("Generic Names: " + ", ".join(doc.generic_names))
            parts.append(doc.raw_full_text)
        for snip in self.snippets:
            if snip.source_id == sid:
                parts.append(snip.section_name + "\n" + snip.original_text)
        return "\n".join(parts)

    def is_source_fetched(self, source_id: str) -> bool:
        sid = source_id.strip().lower() if "-" in source_id else source_id.strip()
        return sid in self.fetched_documents or any(s.source_id == sid for s in self.snippets)

    def is_search_only(self, source_id: str) -> bool:
        sid = source_id.strip().lower() if "-" in source_id else source_id.strip()
        return sid in self.search_results and not self.is_source_fetched(sid)

    def check_url_matches_source(self, source_id: str, url: str) -> bool:
        sid = source_id.strip().lower() if "-" in source_id else source_id.strip()
        doc = self.fetched_documents.get(sid)
        if not doc:
            return False
        u_norm = url.strip().rstrip("/").lower()
        allowed = {doc.url.rstrip("/").lower()}
        if doc.source_type == "DailyMed":
            allowed.add(f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/{sid}.xml")
            allowed.add(f"https://dailymed.nlm.nih.gov/dailymed/druginfo.cfm?setid={sid}")
        else:
            allowed.add(f"https://pubmed.ncbi.nlm.nih.gov/{sid}")
        return u_norm in allowed

    def locate_quote_source(self, quote: str, claimed_source_id: str) -> tuple[bool, str | None]:
        """Verify quote belongs to claimed_source_id; otherwise check if it belongs to another doc."""
        sid = claimed_source_id.strip().lower() if "-" in claimed_source_id else claimed_source_id.strip()
        corpus = self.get_document_corpus(sid)
        if corpus and match_quote_in_text(quote, corpus):
            return True, sid

        for other_id in list(self.fetched_documents.keys()):
            if other_id == sid:
                continue
            other_corpus = self.get_document_corpus(other_id)
            if other_corpus and match_quote_in_text(quote, other_corpus):
                return False, other_id
        return False, None

    def get_snippet_by_id(self, evidence_id: str) -> EvidenceSnippet | None:
        """Look up an EvidenceSnippet by its EvidenceStore ID (e.g. EV-001)."""
        key = evidence_id.strip().strip("[]").upper()
        for snip in self.snippets:
            if snip.evidence_id.upper() == key:
                return snip
        return None

    def pending_search_candidates(self) -> list[SearchResultRecord]:
        """Return unfetched search results prioritized by clinical source value."""
        from pharma_agent.clients.pubmed import score_publication_types

        fetched_dm_queries = {
            self.search_results[sid].query.strip().lower()
            for sid in self.fetched_documents
            if sid in self.search_results and self.search_results[sid].source_type == "DailyMed"
        }

        pending = [
            rec
            for sid, rec in self.search_results.items()
            if not self.is_source_fetched(sid)
        ]

        def _rank(rec: SearchResultRecord) -> tuple[int, int]:
            if rec.source_type == "DailyMed":
                needs_drug = 1 if rec.query.strip().lower() not in fetched_dm_queries else 0
                return (2 if needs_drug else 0, 80)
            ev_score, _ = score_publication_types(rec.pub_types)
            return (1, ev_score)

        return sorted(pending, key=_rank, reverse=True)

    def all_evidence_corpus(self) -> str:
        return "\n".join(self.get_document_corpus(sid) for sid in self.fetched_documents)

    def prioritized_snippets(self) -> list[EvidenceSnippet]:
        """Return deduplicated snippets ordered by clinical/regulatory priority."""
        return sorted(self.snippets, key=lambda s: (-s.priority_score, s.evidence_id))


def hydrate_conclusion_from_store(
    draft: Any,
    store: EvidenceStore,
) -> tuple[Any, list[str]]:
    """Hydrate CompactConclusionDraft into strict ClinicalConclusion using EvidenceStore metadata.

    Never fabricates missing evidence IDs: unknown evidence_id values are mapped to
    sentinel MISSING refs and returned in nonexistent_evidence_ids so Level 2/3 verification fails.
    """
    from pharma_agent.models import (
        CategoryStatuses,
        ClinicalConclusion,
        MedicalFinding,
        SourceReference,
        SupportingEvidenceRef,
    )

    nonexistent_evidence_ids: list[str] = []
    sources_by_id: dict[str, SourceReference] = {}

    buckets: dict[str, list[MedicalFinding]] = {
        "drug_interaction": [],
        "absolute_contraindication": [],
        "relative_contraindication": [],
        "individual_risk_factor": [],
        "allergy_risk": [],
        "ingredient_duplication": [],
        "data_insufficiency": [],
    }

    for compact in draft.findings:
        hydrated_refs: list[SupportingEvidenceRef] = []
        for ref in compact.supporting_evidence:
            snip = store.get_snippet_by_id(ref.evidence_id)
            if snip is not None:
                hydrated_refs.append(
                    SupportingEvidenceRef(
                        evidence_id=snip.evidence_id,
                        source_type=snip.source_type,
                        source_id=snip.source_id,
                        url=snip.url,
                        section_name=snip.section_name,
                        quote=ref.quote,
                    )
                )
                if snip.source_id not in sources_by_id:
                    sources_by_id[snip.source_id] = SourceReference(
                        source_type=snip.source_type,
                        source_id=snip.source_id,
                        title=snip.document_title,
                        url=snip.url,
                    )
            else:
                missing_id = ref.evidence_id.strip()
                nonexistent_evidence_ids.append(missing_id)
                hydrated_refs.append(
                    SupportingEvidenceRef(
                        evidence_id=missing_id,
                        source_type="PubMed",
                        source_id=f"MISSING:{missing_id}",
                        url="https://invalid.local/missing-evidence",
                        section_name="unknown",
                        quote=ref.quote,
                    )
                )

        finding = MedicalFinding(
            category=compact.category,
            title=compact.title,
            related_drugs_or_substances=compact.related_drugs_or_substances,
            clinical_significance=compact.clinical_significance,
            description=compact.description,
            rationale=compact.rationale,
            potential_consequences=compact.potential_consequences,
            applicable_patient_data=compact.applicable_patient_data,
            supporting_evidence=hydrated_refs,
            evidence_sufficiency=compact.evidence_sufficiency,
            contraindication_condition_from_label=compact.contraindication_condition_from_label,
            confirmed_patient_condition=compact.confirmed_patient_condition,
        )
        buckets[compact.category].append(finding)

    # Derive category_statuses deterministically from populated buckets + draft empty_category_statuses
    base_st = draft.empty_category_statuses
    fallback_empty = "insufficient_data" if draft.insufficient_evidence else "not_detected"

    def _resolve_status(items: list[MedicalFinding], raw_status: str) -> str:
        if items:
            return "detected"
        if raw_status == "detected":
            return fallback_empty
        return raw_status

    statuses = CategoryStatuses(
        drug_interactions=_resolve_status(buckets["drug_interaction"], base_st.drug_interactions),  # type: ignore[arg-type]
        absolute_contraindications=_resolve_status(buckets["absolute_contraindication"], base_st.absolute_contraindications),  # type: ignore[arg-type]
        relative_contraindications=_resolve_status(buckets["relative_contraindication"], base_st.relative_contraindications),  # type: ignore[arg-type]
        individual_risk_factors=_resolve_status(buckets["individual_risk_factor"], base_st.individual_risk_factors),  # type: ignore[arg-type]
        allergy_risks=_resolve_status(buckets["allergy_risk"], base_st.allergy_risks),  # type: ignore[arg-type]
        ingredient_duplications=_resolve_status(buckets["ingredient_duplication"], base_st.ingredient_duplications),  # type: ignore[arg-type]
        data_insufficiencies=_resolve_status(buckets["data_insufficiency"], base_st.data_insufficiencies),  # type: ignore[arg-type]
    )

    conclusion = ClinicalConclusion(
        drug_interactions=buckets["drug_interaction"],
        absolute_contraindications=buckets["absolute_contraindication"],
        relative_contraindications=buckets["relative_contraindication"],
        individual_risk_factors=buckets["individual_risk_factor"],
        allergy_risks=buckets["allergy_risk"],
        ingredient_duplications=buckets["ingredient_duplication"],
        data_insufficiencies=buckets["data_insufficiency"],
        category_statuses=statuses,
        overall_clinical_significance=draft.overall_clinical_significance,
        summary_rationale=draft.summary_rationale,
        unexplored_questions=draft.unexplored_questions,
        sources=list(sources_by_id.values()),
        limitations=draft.limitations,
        insufficient_evidence=draft.insufficient_evidence,
    )
    return conclusion, list(dict.fromkeys(nonexistent_evidence_ids))
