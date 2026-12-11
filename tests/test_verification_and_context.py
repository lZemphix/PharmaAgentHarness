"""Tests for strict conclusion schema, EvidenceStore, 5-level verification, and ContextManager."""

from __future__ import annotations

import httpx
import pytest
from pydantic import ValidationError

from pharma_agent.config import AppConfig
from pharma_agent.context_manager import ContextManager
from pharma_agent.evidence_store import EvidenceStore, FetchedDocumentRecord, SearchResultRecord, match_quote_in_text
from pharma_agent.models import (
    CategoryStatuses,
    ClinicalConclusion,
    CriticReview,
    MedicalFinding,
    MedicationEntry,
    PatientCaseInput,
    PatientProfile,
    SupportingEvidenceRef,
)
from pharma_agent.verification import merge_with_critic_review, run_programmatic_verification


WARFARIN_ID = "73b8e5ab-86f8-44f8-b290-346acb81c9ae"
ASPIRIN_ID = "11111111-1111-4111-8111-111111111111"


def _build_valid_conclusion(
    *,
    source_id: str = WARFARIN_ID,
    url: str = f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={WARFARIN_ID}",
    quote: str = "NSAIDs such as ibuprofen increase risk of serious gastrointestinal bleeding.",
    extra_contra: list[MedicalFinding] | None = None,
    summary_rationale: str = "Высокий риск кровотечения при сочетании варфарина и ибупрофена.",
) -> ClinicalConclusion:
    finding = MedicalFinding(
        category="drug_interaction",
        title="Warfarin + Ibuprofen",
        related_drugs_or_substances=["Warfarin", "Ibuprofen"],
        clinical_significance="high",
        description="Совместный приём повышает риск кровотечений.",
        rationale="НПВС нарушают агрегацию тромбоцитов и повреждают слизистую ЖКТ на фоне антикоагуляции.",
        potential_consequences="Желудочно-кишечное или системное кровотечение.",
        applicable_patient_data=["История эпизода гастродуоденита"],
        supporting_evidence=[
            SupportingEvidenceRef(
                evidence_id="EV-001",
                source_type="DailyMed",
                source_id=source_id,
                url=url,
                section_name="drug_interactions",
                quote=quote,
            )
        ],
        evidence_sufficiency="high",
    )
    contra_list = extra_contra or []
    return ClinicalConclusion(
        drug_interactions=[finding],
        absolute_contraindications=contra_list,
        category_statuses=CategoryStatuses(
            drug_interactions="detected",
            absolute_contraindications="detected" if contra_list else "not_detected",
        ),
        overall_clinical_significance="high",
        summary_rationale=summary_rationale,
        sources=[],
        limitations=["Ограничено данными DailyMed."],
        insufficient_evidence=False,
    )


def _populated_store() -> EvidenceStore:
    store = EvidenceStore()
    store.add_fetched_document(
        FetchedDocumentRecord(
            source_type="DailyMed",
            source_id=WARFARIN_ID,
            title="WARFARIN SODIUM",
            url=f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={WARFARIN_ID}",
            published_or_updated_at="20261109",
            retrieved_at="2026-12-10T12:00:00Z",
            tool_name="get_label_section",
            raw_full_text="NSAIDs such as ibuprofen increase risk of serious gastrointestinal bleeding. Monitor INR closely.",
        )
    )
    store.add_fetched_document(
        FetchedDocumentRecord(
            source_type="DailyMed",
            source_id=ASPIRIN_ID,
            title="ASPIRIN",
            url=f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={ASPIRIN_ID}",
            published_or_updated_at="20261001",
            retrieved_at="2026-12-10T12:00:00Z",
            tool_name="get_label_section",
            raw_full_text="Ibuprofen may interfere with the antiplatelet effect of low-dose aspirin.",
        )
    )
    return store


def test_strict_schema_rejects_empty_contraindication_and_empty_allergy_risk():
    # Empty contraindication missing label/patient condition and rationale
    with pytest.raises(ValidationError):
        MedicalFinding(
            category="absolute_contraindication",
            title="   ",
            related_drugs_or_substances=["Metformin"],
            clinical_significance="high",
            description="desc",
            rationale="rationale",
            potential_consequences="consequences",
            applicable_patient_data=["CKD"],
            supporting_evidence=[
                SupportingEvidenceRef(
                    source_type="DailyMed",
                    source_id=WARFARIN_ID,
                    url=f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={WARFARIN_ID}",
                    section_name="contraindications",
                    quote="Contraindicated in severe renal impairment.",
                )
            ],
            evidence_sufficiency="high",
        )

    # Empty allergy risk missing supporting_evidence and rationale
    with pytest.raises(ValidationError):
        MedicalFinding(
            category="allergy_risk",
            title="Allergy risk",
            related_drugs_or_substances=["Amoxicillin"],
            clinical_significance="high",
            description="Penicillin allergy",
            rationale="   ",
            potential_consequences="Anaphylaxis",
            applicable_patient_data=["Penicillin allergy"],
            supporting_evidence=[],
            evidence_sufficiency="high",
        )


def test_ellipsis_and_typography_quote_matching():
    doc = "NSAIDs such as ibuprofen\n increase risk of “serious” gastrointestinal—bleeding in patients."
    assert match_quote_in_text(
        'NSAIDs such as ibuprofen ... "serious" gastrointestinal-bleeding',
        doc,
    ) is True
    assert match_quote_in_text("bleeding ... NSAIDs", doc) is False  # wrong order!


def test_verification_catches_nonexistent_and_search_only_sources():
    store = _populated_store()
    search_only_pmid = "98765432"
    store.add_search_results(
        [
            SearchResultRecord(
                source_type="PubMed",
                source_id=search_only_pmid,
                title="Unfetched paper",
                url=f"https://pubmed.ncbi.nlm.nih.gov/{search_only_pmid}/",
                query="warfarin",
                tool_name="search_research",
            )
        ]
    )
    case = PatientCaseInput(patient=PatientProfile(age=67, sex="male", risk_factors=["История эпизода гастродуоденита"]))

    # 1. Nonexistent source ID
    c_nonexist = _build_valid_conclusion(
        source_id="00000000-0000-0000-0000-000000000000",
        url="https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=00000000-0000-0000-0000-000000000000",
    )
    rep1 = run_programmatic_verification(c_nonexist, store, case)
    assert rep1.level_2_sources.status == "failed"
    assert "00000000-0000-0000-0000-000000000000" in rep1.nonexistent_source_ids

    # 2. Search-only source (found in search, document never fetched!)
    c_search_only = _build_valid_conclusion(
        source_id=search_only_pmid,
        url=f"https://pubmed.ncbi.nlm.nih.gov/{search_only_pmid}/",
    )
    rep2 = run_programmatic_verification(c_search_only, store, case)
    assert rep2.level_2_sources.status == "failed"
    assert search_only_pmid in rep2.unfetched_search_only_ids


def test_verification_catches_missing_quote_and_wrong_document_attribution():
    store = _populated_store()
    case = PatientCaseInput(patient=PatientProfile(age=67, sex="male", risk_factors=["История эпизода гастродуоденита"]))

    # Quote absent from ALL docs
    c_missing = _build_valid_conclusion(quote="This sentence does not exist anywhere in the label.")
    rep_missing = run_programmatic_verification(c_missing, store, case)
    assert rep_missing.level_3_quotes.status == "failed"
    assert len(rep_missing.missing_quotes) == 1

    # Quote exists in ASPIRIN_ID, falsely attributed to WARFARIN_ID!
    c_wrong_doc = _build_valid_conclusion(
        source_id=WARFARIN_ID,
        quote="Ibuprofen may interfere with the antiplatelet effect of low-dose aspirin.",
    )
    rep_wrong = run_programmatic_verification(c_wrong_doc, store, case)
    assert rep_wrong.level_3_quotes.status == "failed"
    assert len(rep_wrong.wrong_document_attributions) == 1
    assert ASPIRIN_ID in rep_wrong.wrong_document_attributions[0]


def test_verification_catches_gastroduodenitis_escalated_to_peptic_ulcer():
    store = _populated_store()
    case = PatientCaseInput(
        patient=PatientProfile(age=67, sex="male", risk_factors=["История эпизода гастродуоденита"]),
        current_medications=[MedicationEntry(name="Warfarin")],
        planned_medications=[MedicationEntry(name="Ibuprofen")],
    )
    fake_contra = MedicalFinding(
        category="absolute_contraindication",
        title="Язвенная болезнь и ЖК-кровотечение",
        related_drugs_or_substances=["Ibuprofen"],
        clinical_significance="high",
        description="Абсолютное противопоказание из-за язвенной болезни.",
        rationale="НПВС противопоказаны при активной язвенной болезни.",
        potential_consequences="Перфорация или массивное кровотечение.",
        applicable_patient_data=["Язвенная болезнь и кровотечение в анамнезе"],
        contraindication_condition_from_label="Active peptic ulcer or GI bleeding",
        confirmed_patient_condition="Язвенная болезнь и ЖК-кровотечение в анамнезе",
        supporting_evidence=[
            SupportingEvidenceRef(
                source_type="DailyMed",
                source_id=WARFARIN_ID,
                url=f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={WARFARIN_ID}",
                section_name="drug_interactions",
                quote="NSAIDs such as ibuprofen increase risk of serious gastrointestinal bleeding.",
            )
        ],
        evidence_sufficiency="high",
    )
    c = _build_valid_conclusion(extra_contra=[fake_contra])
    rep = run_programmatic_verification(c, store, case)
    assert rep.level_5_patient_consistency.status == "failed"
    assert any("отсутствует во входных данных" in x or "приписано состояние" in x for x in rep.unsupported_patient_claims)

    critic = CriticReview(
        approved=True,
        level_4_medical_relevance_passed=True,
        level_5_patient_consistency_passed=True,
    )
    merged = merge_with_critic_review(rep, critic)
    assert merged.overall_status == "incomplete_verification"


def test_context_manager_server_tokenize_and_compaction():
    def tok_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/tokenize":
            content = request.content.decode("utf-8")
            # Simulate 1 token per 3 chars
            return httpx.Response(200, json={"tokens": list(range(max(1, len(content) // 3)))})
        return httpx.Response(404)

    cfg = AppConfig(
        llm_base_url="http://127.0.0.1:8080/v1",
        llm_context_size=2048,
        context_reserved_output_tokens=512,
        context_safety_margin_tokens=256,
        context_soft_limit_ratio=0.5,
    )
    cm = ContextManager(cfg, tokenizer_transport=httpx.MockTransport(tok_handler), enable_server_tokenize=True)
    msgs = [
        {"role": "system", "content": "System prompt"},
        {"role": "user", "content": "Patient data"},
        {"role": "assistant", "content": "Calling tool"},
        {"role": "tool", "content": "Very long tool output " * 120},
        {"role": "assistant", "content": "Next call"},
        {"role": "tool", "content": "Recent output"},
    ]
    compacted, snap, was_compacted = cm.compact_evidence_messages(msgs)
    assert was_compacted is True
    assert "[COMPACTED_IN_CONTEXT" in compacted[3]["content"]
    assert compacted[1]["content"] == "Patient data"  # original patient prompt preserved
    cm.close()
