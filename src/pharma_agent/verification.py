"""5-level verification engine replacing shallow ID-only checks."""

from __future__ import annotations

import re

from pharma_agent.evidence_store import EvidenceStore
from pharma_agent.models import (
    ClinicalConclusion,
    CriticReview,
    MultiLevelVerificationReport,
    PatientCaseInput,
    VerificationLevelResult,
)

_PCT_REGEX = re.compile(r"\b\d{1,3}(?:[.,]\d+)?\s*%")

_UNSAFE_SAFETY_PATTERNS = (
    re.compile(r"\bтерапия\s+(?:полностью\s+)?безопасна\b", re.IGNORECASE),
    re.compile(r"\bназначение\s+безопасно\b", re.IGNORECASE),
    re.compile(r"\bрисков\s+не\s+выявлено\b.*\bбезопасн", re.IGNORECASE),
    re.compile(r"\btherapy\s+is\s+(?:completely\s+)?safe\b", re.IGNORECASE),
)

# Common clinical escalation hallucinations to catch programmatically if absent from patient input
_UNCONFIRMED_CONDITION_MARKERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("язвенная болезнь", ("язв", "ulcer", "peptic ulcer")),
    ("желудочно-кишечное кровотечение в анамнезе", ("кровотеч", "bleeding", "hemorrhage", "melena")),
    ("беременность", ("беремен", "pregnan")),
    ("лактация", ("лактац", "кормлен", "lactat", "breastfeed")),
    ("печёночная недостаточность / цирроз", ("цирроз", "печёночн", "печеночн", "hepatic failure", "cirrhosis")),
    ("анафилаксия", ("анафилак", "anaphylax")),
)


def _patient_input_text(case: PatientCaseInput) -> str:
    parts = [
        case.patient.sex or "",
        str(case.patient.age) if case.patient.age is not None else "",
        " ".join(case.patient.chronic_conditions),
        " ".join(case.patient.allergies),
        " ".join(case.patient.risk_factors),
        " ".join(m.name for m in case.current_medications),
        " ".join(m.name for m in case.planned_medications),
    ]
    return " | ".join(parts).lower()


def _check_patient_consistency_programmatic(
    conclusion: ClinicalConclusion,
    case: PatientCaseInput,
) -> list[str]:
    """Verify contraindications and applicable_patient_data do not invent unconfirmed conditions."""
    issues: list[str] = []
    patient_corpus = _patient_input_text(case)

    for finding in conclusion.all_findings():
        # Check explicit confirmed_patient_condition on contraindications
        if finding.category in ("absolute_contraindication", "relative_contraindication"):
            claimed = (finding.confirmed_patient_condition or "").strip().lower()
            # Token overlap check + marker escalation check
            tokens = [t for t in re.findall(r"[a-zа-яё0-9]+", claimed) if len(t) >= 4]
            if tokens and not any(tok in patient_corpus for tok in tokens):
                issues.append(
                    f"Противопоказание '{finding.title}': указанное состояние пациента "
                    f"'{finding.confirmed_patient_condition}' отсутствует во входных данных пациента."
                )

            # Check if label condition was falsely treated as confirmed when patient only had mild condition
            for label_ru, stems in _UNCONFIRMED_CONDITION_MARKERS:
                claimed_has = any(st in claimed for st in stems)
                patient_has = any(st in patient_corpus for st in stems)
                if claimed_has and not patient_has:
                    issues.append(
                        f"Противопоказание '{finding.title}': пациенту приписано состояние '{label_ru}', "
                        f"которого нет во входных данных."
                    )

        # Also check applicable_patient_data for fabricated severe diagnoses when asserting contraindications
        for app_item in finding.applicable_patient_data:
            low = app_item.lower()
            if finding.category in ("absolute_contraindication", "relative_contraindication", "allergy_risk"):
                for label_ru, stems in _UNCONFIRMED_CONDITION_MARKERS:
                    if any(st in low for st in stems) and not any(st in patient_corpus for st in stems):
                        issues.append(
                            f"Находка '{finding.title}': в applicable_patient_data указано '{app_item}' ({label_ru}), "
                            f"отсутствующее во входных данных пациента."
                        )

    return list(dict.fromkeys(issues))


def run_programmatic_verification(
    conclusion: ClinicalConclusion,
    store: EvidenceStore,
    case: PatientCaseInput,
    structural_errors: list[str] | None = None,
) -> MultiLevelVerificationReport:
    """Execute Levels 1, 2, 3, and programmatic Level 5 checks against EvidenceStore & patient input."""
    # Level 1: Structural
    l1_details = list(structural_errors or [])
    for finding in conclusion.all_findings():
        if not finding.rationale.strip():
            l1_details.append(f"Отсутствует обоснование у находки '{finding.title}'.")
        if finding.category != "data_insufficiency" and not finding.supporting_evidence:
            l1_details.append(f"Отсутствуют подтверждающие доказательства у находки '{finding.title}'.")

    level_1 = VerificationLevelResult(
        level=1,
        name="Структурная проверка",
        status="failed" if l1_details else "passed",
        details=l1_details or ["JSON-схема, обязательные поля, перечисления и статусы категорий корректны."],
    )

    # Level 2: Sources (must be genuinely FETCHED, not merely returned in search results)
    verified_ids: set[str] = set()
    unfetched_search_only: set[str] = set()
    nonexistent_ids: set[str] = set()
    url_mismatches: list[str] = []

    def _inspect_source(source_type: str, raw_id: str, raw_url: str, context_label: str) -> None:
        if raw_id.startswith("MISSING:"):
            nonexistent_ids.add(raw_id.removeprefix("MISSING:"))
            return
        sid = raw_id.strip().lower() if source_type == "DailyMed" or "-" in raw_id else raw_id.strip()
        if store.is_source_fetched(sid):
            verified_ids.add(sid)
            if not store.check_url_matches_source(sid, raw_url):
                url_mismatches.append(f"{context_label}: URL '{raw_url}' не соответствует документу {sid}.")
        elif store.is_search_only(sid):
            unfetched_search_only.add(sid)
        else:
            nonexistent_ids.add(sid)

    for finding in conclusion.all_findings():
        for ref in finding.supporting_evidence:
            _inspect_source(ref.source_type, ref.source_id, ref.url, f"Находка '{finding.title}'")

    for src in conclusion.sources:
        _inspect_source(src.source_type, src.source_id, src.url, "Список sources")

    l2_details: list[str] = []
    if unfetched_search_only:
        l2_details.append(
            "Источники найдены в поиске, но документ не был загружен (search-only): "
            + ", ".join(sorted(unfetched_search_only))
        )
    if nonexistent_ids:
        l2_details.append(
            "Указаны несуществующие / не полученные инструментами идентификаторы источников: "
            + ", ".join(sorted(nonexistent_ids))
        )
    l2_details.extend(url_mismatches)

    level_2 = VerificationLevelResult(
        level=2,
        name="Проверка источников",
        status="failed" if l2_details else "passed",
        details=l2_details or [f"Все использованные источники ({len(verified_ids)}) фактически загружены инструментами."],
    )

    # Level 3: Quotes (quote must exist sequentially in the EXACT claimed document!)
    verified_quotes_count = 0
    missing_quotes: list[str] = []
    wrong_doc_attributions: list[str] = []

    for finding in conclusion.all_findings():
        for ref in finding.supporting_evidence:
            if ref.source_id.startswith("MISSING:"):
                missing_id = ref.source_id.removeprefix("MISSING:")
                missing_quotes.append(
                    f"[{finding.title}] Цитата ссылается на несуществующий evidence_id {missing_id}: '{ref.quote[:80]}'"
                )
                continue
            sid = ref.source_id.strip().lower() if ref.source_type == "DailyMed" or "-" in ref.source_id else ref.source_id.strip()
            if not store.is_source_fetched(sid):
                missing_quotes.append(f"[{finding.title}] Цитата для незагруженного документа {sid}: '{ref.quote[:80]}'")
                continue
            matched_claimed, actual_doc = store.locate_quote_source(ref.quote, sid)
            if matched_claimed:
                verified_quotes_count += 1
            elif actual_doc is not None:
                wrong_doc_attributions.append(
                    f"[{finding.title}] Цитата приписана {sid}, но фактически принадлежит документу {actual_doc}: '{ref.quote[:80]}'"
                )
            else:
                missing_quotes.append(
                    f"[{finding.title}] Цитата не найдена в тексте документа {sid}: '{ref.quote[:80]}'"
                )

    l3_details = wrong_doc_attributions + missing_quotes
    level_3 = VerificationLevelResult(
        level=3,
        name="Проверка цитат",
        status="failed" if l3_details else "passed",
        details=l3_details or [f"Все цитаты ({verified_quotes_count}) дословно/фрагментарно подтверждены в указанных документах."],
    )

    # Level 5 (Programmatic part): Patient Consistency + unsupported percentages + unsafe claims without docs
    unsupported_patient_claims = _check_patient_consistency_programmatic(conclusion, case)

    evidence_corpus = store.all_evidence_corpus()
    ungrounded_percentages: list[str] = []
    conclusion_dump = conclusion.model_dump_json()
    for pct in sorted(set(_PCT_REGEX.findall(conclusion_dump))):
        pct_compact = pct.replace(" ", "").replace(",", ".")
        if pct not in evidence_corpus and pct_compact not in evidence_corpus.replace(" ", ""):
            ungrounded_percentages.append(pct)

    unsafe_claim = False
    if len(store.fetched_documents) == 0:
        for pat in _UNSAFE_SAFETY_PATTERNS:
            if pat.search(conclusion.summary_rationale):
                unsafe_claim = True
                break
        if not conclusion.insufficient_evidence:
            unsupported_patient_claims.append(
                "Не загружено ни одного документа, но флаг insufficient_evidence=false."
            )

    l5_details = list(unsupported_patient_claims)
    if ungrounded_percentages:
        l5_details.append(f"Неподтверждённые процентные значения: {', '.join(ungrounded_percentages)}")
    if unsafe_claim:
        l5_details.append("Утверждение о безопасности терапии при отсутствии загруженных источников.")

    level_5 = VerificationLevelResult(
        level=5,
        name="Согласованность с данными пациента",
        status="failed" if l5_details else "passed",
        details=l5_details or ["Приписанные данные соответствуют профилю пациента; неподтверждённые проценты отсутствуют."],
    )

    # Level 4 starts as skipped until critic runs
    level_4 = VerificationLevelResult(
        level=4,
        name="Медицинская релевантность (LLM-проверка)",
        status="skipped",
        details=["Ожидает этапа критической проверки моделью."],
    )

    return _build_final_report(
        level_1=level_1,
        level_2=level_2,
        level_3=level_3,
        level_4=level_4,
        level_5=level_5,
        verified_ids=sorted(verified_ids),
        unfetched_search_only=sorted(unfetched_search_only),
        nonexistent_ids=sorted(nonexistent_ids),
        url_mismatches=url_mismatches,
        verified_quotes_count=verified_quotes_count,
        missing_quotes=missing_quotes,
        wrong_doc_attributions=wrong_doc_attributions,
        unsupported_patient_claims=unsupported_patient_claims,
        irrelevant_evidence_issues=[],
        ungrounded_percentages=ungrounded_percentages,
        unsafe_claim=unsafe_claim,
        critic_review=None,
    )


def merge_with_critic_review(
    base: MultiLevelVerificationReport,
    critic: CriticReview | None,
    critic_error: str | None = None,
) -> MultiLevelVerificationReport:
    """Combine programmatic verification (Levels 1,2,3,5) with Stage 4 LLM critic (Levels 4,5)."""
    level_4 = base.level_4_medical_relevance.model_copy(deep=True)
    level_5 = base.level_5_patient_consistency.model_copy(deep=True)
    unsupported_patient = list(base.unsupported_patient_claims)
    irrelevant_issues = list(base.irrelevant_evidence_issues)

    if critic is not None:
        l4_issues: list[str] = []
        l5_critic_issues: list[str] = []
        for iss in critic.issues:
            formatted = f"[{iss.issue_type} / {iss.severity}] {iss.target_finding_title}: {iss.explanation}".strip()
            if iss.issue_type in ("patient_data_substitution", "false_contraindication"):
                l5_critic_issues.append(formatted)
                if iss.severity in ("high", "medium"):
                    unsupported_patient.append(formatted)
            else:
                l4_issues.append(formatted)
                if iss.severity in ("high", "medium"):
                    irrelevant_issues.append(formatted)

        l4_passed = critic.level_4_medical_relevance_passed and not any(
            i.severity == "high"
            and i.issue_type not in ("patient_data_substitution", "false_contraindication")
            for i in critic.issues
        )
        level_4 = VerificationLevelResult(
            level=4,
            name="Медицинская релевантность (LLM-проверка)",
            status="passed" if l4_passed else "failed",
            details=l4_issues or [critic.summary or "Критическая проверка медицинской релевантности пройдена."],
        )

        l5_passed = (
            base.level_5_patient_consistency.status == "passed"
            and critic.level_5_patient_consistency_passed
            and not l5_critic_issues
        )
        merged_l5_details = [
            d for d in base.level_5_patient_consistency.details if "соответствуют профилю" not in d
        ] + l5_critic_issues
        level_5 = VerificationLevelResult(
            level=5,
            name="Согласованность с данными пациента",
            status="passed" if l5_passed else "failed",
            details=merged_l5_details or ["Согласованность с данными пациента подтверждена."],
        )
    elif critic_error:
        level_4 = VerificationLevelResult(
            level=4,
            name="Медицинская релевантность (LLM-проверка)",
            status="skipped",
            details=[f"Критическая LLM-проверка не выполнена: {critic_error}"],
        )

    return _build_final_report(
        level_1=base.level_1_structural,
        level_2=base.level_2_sources,
        level_3=base.level_3_quotes,
        level_4=level_4,
        level_5=level_5,
        verified_ids=base.verified_source_ids,
        unfetched_search_only=base.unfetched_search_only_ids,
        nonexistent_ids=base.nonexistent_source_ids,
        url_mismatches=base.url_mismatches,
        verified_quotes_count=base.verified_quotes_count,
        missing_quotes=base.missing_quotes,
        wrong_doc_attributions=base.wrong_document_attributions,
        unsupported_patient_claims=list(dict.fromkeys(unsupported_patient)),
        irrelevant_evidence_issues=list(dict.fromkeys(irrelevant_issues)),
        ungrounded_percentages=base.ungrounded_percentages,
        unsafe_claim=base.unsafe_claim_without_evidence,
        critic_review=critic,
    )


def _build_final_report(
    *,
    level_1: VerificationLevelResult,
    level_2: VerificationLevelResult,
    level_3: VerificationLevelResult,
    level_4: VerificationLevelResult,
    level_5: VerificationLevelResult,
    verified_ids: list[str],
    unfetched_search_only: list[str],
    nonexistent_ids: list[str],
    url_mismatches: list[str],
    verified_quotes_count: int,
    missing_quotes: list[str],
    wrong_doc_attributions: list[str],
    unsupported_patient_claims: list[str],
    irrelevant_evidence_issues: list[str],
    ungrounded_percentages: list[str],
    unsafe_claim: bool,
    critic_review: CriticReview | None,
) -> MultiLevelVerificationReport:
    levels = [level_1, level_2, level_3, level_4, level_5]
    warnings: list[str] = []
    for lv in levels:
        if lv.status == "failed":
            warnings.extend(f"[Уровень {lv.level}: {lv.name}] {d}" for d in lv.details)
        elif lv.status == "skipped":
            warnings.extend(f"[Уровень {lv.level}: {lv.name} — пропущен] {d}" for d in lv.details)

    if any(lv.status == "failed" for lv in (level_1, level_2, level_3, level_5)):
        overall = "incomplete_verification" if level_1.status == "passed" else "failed"
    elif level_4.status == "failed":
        overall = "incomplete_verification"
    elif any(lv.status == "skipped" for lv in levels):
        overall = "incomplete_verification"
    else:
        overall = "verified"

    return MultiLevelVerificationReport(
        overall_status=overall,
        level_1_structural=level_1,
        level_2_sources=level_2,
        level_3_quotes=level_3,
        level_4_medical_relevance=level_4,
        level_5_patient_consistency=level_5,
        verified_source_ids=verified_ids,
        unfetched_search_only_ids=unfetched_search_only,
        nonexistent_source_ids=nonexistent_ids,
        url_mismatches=url_mismatches,
        verified_quotes_count=verified_quotes_count,
        missing_quotes=missing_quotes,
        wrong_document_attributions=wrong_doc_attributions,
        unsupported_patient_claims=unsupported_patient_claims,
        irrelevant_evidence_issues=irrelevant_evidence_issues,
        ungrounded_percentages=ungrounded_percentages,
        unsafe_claim_without_evidence=unsafe_claim,
        critic_review=critic_review,
        warnings=warnings,
    )
