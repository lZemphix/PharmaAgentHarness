"""Strict Pydantic data models for v2.0 multi-stage CDSS harness."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


def _require_non_empty(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"Field '{field_name}' must be a non-empty string.")
    return cleaned


# --- Input Schemas ---


class MedicationEntry(BaseModel):
    """Single current or planned medication entry."""

    name: str = Field(..., min_length=1)
    dosage: str | None = None
    frequency: str | None = None
    route: str | None = None
    period: str | None = None


class PatientProfile(BaseModel):
    """Synthetic patient clinical profile (never transmitted to external APIs)."""

    age: int | None = Field(default=None, ge=0, le=130)
    sex: str | None = None
    chronic_conditions: list[str] = Field(default_factory=list)
    allergies: list[str] = Field(default_factory=list)
    risk_factors: list[str] = Field(default_factory=list)


class PatientCaseInput(BaseModel):
    """Top-level JSON schema for an analysis scenario."""

    scenario_id: str | None = None
    description: str | None = None
    patient: PatientProfile
    current_medications: list[MedicationEntry] = Field(default_factory=list)
    planned_medications: list[MedicationEntry] = Field(default_factory=list)
    simulation_mode: str | None = None


# --- Tool Argument Schemas ---


class SearchDrugArgs(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)


class GetDrugLabelArgs(BaseModel):
    id: str = Field(..., min_length=8, max_length=64)


class GetLabelSectionArgs(BaseModel):
    id: str = Field(..., min_length=8, max_length=64)
    section: str = Field(..., min_length=2, max_length=80)


class SearchResearchArgs(BaseModel):
    query: str = Field(..., min_length=2, max_length=150)


class GetResearchArgs(BaseModel):
    id: str = Field(..., min_length=1, max_length=20)


# --- Stage 1: Research Plan ---


class ResearchPlan(BaseModel):
    """Structured Stage 1 research plan produced before calling medical tools."""

    drugs_to_identify: list[str] = Field(default_factory=list)
    research_directions: list[str] = Field(default_factory=list)
    required_label_sections: list[str] = Field(default_factory=list)
    pubmed_queries: list[str] = Field(default_factory=list)
    missing_patient_info: list[str] = Field(default_factory=list)
    questions_to_answer: list[str] = Field(default_factory=list)


# --- Stage 3: Strict Structured Clinical Conclusion ---

FindingCategory = Literal[
    "drug_interaction",
    "absolute_contraindication",
    "relative_contraindication",
    "individual_risk_factor",
    "allergy_risk",
    "ingredient_duplication",
    "data_insufficiency",
]

ClinicalSignificance = Literal["high", "moderate", "low", "undetermined"]
EvidenceSufficiency = Literal["high", "moderate", "low", "insufficient"]
CategoryStatus = Literal[
    "detected",
    "not_detected",
    "insufficient_data",
    "not_investigated",
    "source_unavailable",
]
EmptyCategoryStatus = Literal[
    "not_detected",
    "insufficient_data",
    "not_investigated",
    "source_unavailable",
]


class SupportingEvidenceRef(BaseModel):
    """Specific retrieved medical source and verbatim quote supporting a finding."""

    evidence_id: str = Field(default="", description="EvidenceStore ID like EV-001 if available.")
    source_type: Literal["DailyMed", "PubMed"]
    source_id: str = Field(..., min_length=1, description="DailyMed SETID UUID or PubMed PMID.")
    url: str = Field(..., min_length=8)
    section_name: str = Field(..., min_length=1)
    quote: str = Field(..., min_length=3)

    @field_validator("source_id", "url", "section_name", "quote")
    @classmethod
    def _not_blank(cls, v: str, info: Any) -> str:
        return _require_non_empty(v, info.field_name)


class MedicalFinding(BaseModel):
    """Strict medical finding item with non-empty fields and evidence linkage."""

    category: FindingCategory
    title: str = Field(..., min_length=2)
    related_drugs_or_substances: list[str] = Field(..., min_length=1)
    clinical_significance: ClinicalSignificance
    description: str = Field(..., min_length=3)
    rationale: str = Field(..., min_length=3)
    potential_consequences: str = Field(..., min_length=3)
    applicable_patient_data: list[str] = Field(..., min_length=1)
    supporting_evidence: list[SupportingEvidenceRef] = Field(default_factory=list)
    evidence_sufficiency: EvidenceSufficiency
    contraindication_condition_from_label: str | None = None
    confirmed_patient_condition: str | None = None

    @field_validator("title", "description", "rationale", "potential_consequences")
    @classmethod
    def _non_empty_text(cls, v: str, info: Any) -> str:
        return _require_non_empty(v, info.field_name)

    @field_validator("related_drugs_or_substances", "applicable_patient_data")
    @classmethod
    def _non_empty_list_items(cls, v: list[str], info: Any) -> list[str]:
        cleaned = [item.strip() for item in v if item and item.strip()]
        if not cleaned:
            raise ValueError(f"List '{info.field_name}' must contain at least one non-empty entry.")
        return cleaned

    @model_validator(mode="after")
    def _validate_category_rules(self) -> MedicalFinding:
        if self.category in ("absolute_contraindication", "relative_contraindication"):
            if not (self.contraindication_condition_from_label or "").strip():
                raise ValueError(
                    "Contraindications must specify 'contraindication_condition_from_label'."
                )
            if not (self.confirmed_patient_condition or "").strip():
                raise ValueError(
                    "Contraindications must specify 'confirmed_patient_condition' matching patient input."
                )
        if self.category != "data_insufficiency" and not self.supporting_evidence:
            raise ValueError(
                f"Finding '{self.title}' ({self.category}) must cite at least one supporting_evidence item."
            )
        return self


class CategoryStatuses(BaseModel):
    """Explicit status for every finding category so empty arrays are never ambiguous."""

    drug_interactions: CategoryStatus = "not_detected"
    absolute_contraindications: CategoryStatus = "not_detected"
    relative_contraindications: CategoryStatus = "not_detected"
    individual_risk_factors: CategoryStatus = "not_detected"
    allergy_risks: CategoryStatus = "not_detected"
    ingredient_duplications: CategoryStatus = "not_detected"
    data_insufficiencies: CategoryStatus = "not_detected"


class SourceReference(BaseModel):
    """Reference to a retrieved medical document cited in the conclusion."""

    source_type: Literal["DailyMed", "PubMed"]
    source_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    url: str = Field(..., min_length=8)

    @field_validator("source_id", "title", "url")
    @classmethod
    def _non_empty(cls, v: str, info: Any) -> str:
        return _require_non_empty(v, info.field_name)


class ClinicalConclusion(BaseModel):
    """Strict v2.0 medical conclusion schema generated in Stage 3 Synthesis."""

    drug_interactions: list[MedicalFinding] = Field(default_factory=list)
    absolute_contraindications: list[MedicalFinding] = Field(default_factory=list)
    relative_contraindications: list[MedicalFinding] = Field(default_factory=list)
    individual_risk_factors: list[MedicalFinding] = Field(default_factory=list)
    allergy_risks: list[MedicalFinding] = Field(default_factory=list)
    ingredient_duplications: list[MedicalFinding] = Field(default_factory=list)
    data_insufficiencies: list[MedicalFinding] = Field(default_factory=list)

    category_statuses: CategoryStatuses
    overall_clinical_significance: ClinicalSignificance
    summary_rationale: str = Field(..., min_length=5)
    unexplored_questions: list[str] = Field(default_factory=list)
    sources: list[SourceReference] = Field(default_factory=list)
    limitations: list[str] = Field(..., min_length=1)
    insufficient_evidence: bool = False
    disclaimer: str = (
        "Учебный исследовательский прототип СППВР. Не является клинически валидированной системой "
        "и не заменяет консультацию врача или клинического фармаколога."
    )

    @field_validator("summary_rationale")
    @classmethod
    def _non_empty_summary(cls, v: str) -> str:
        return _require_non_empty(v, "summary_rationale")

    @field_validator("limitations")
    @classmethod
    def _non_empty_limitations(cls, v: list[str]) -> list[str]:
        cleaned = [x.strip() for x in v if x and x.strip()]
        if not cleaned:
            raise ValueError("'limitations' must contain at least one non-empty item.")
        return cleaned

    @model_validator(mode="after")
    def _validate_category_consistency(self) -> ClinicalConclusion:
        pairs: list[tuple[str, list[MedicalFinding], str, CategoryStatus]] = [
            ("drug_interactions", self.drug_interactions, "drug_interaction", self.category_statuses.drug_interactions),
            (
                "absolute_contraindications",
                self.absolute_contraindications,
                "absolute_contraindication",
                self.category_statuses.absolute_contraindications,
            ),
            (
                "relative_contraindications",
                self.relative_contraindications,
                "relative_contraindication",
                self.category_statuses.relative_contraindications,
            ),
            (
                "individual_risk_factors",
                self.individual_risk_factors,
                "individual_risk_factor",
                self.category_statuses.individual_risk_factors,
            ),
            ("allergy_risks", self.allergy_risks, "allergy_risk", self.category_statuses.allergy_risks),
            (
                "ingredient_duplications",
                self.ingredient_duplications,
                "ingredient_duplication",
                self.category_statuses.ingredient_duplications,
            ),
            (
                "data_insufficiencies",
                self.data_insufficiencies,
                "data_insufficiency",
                self.category_statuses.data_insufficiencies,
            ),
        ]
        for field_name, items, expected_cat, status in pairs:
            for item in items:
                if item.category != expected_cat:
                    raise ValueError(
                        f"Item '{item.title}' inside '{field_name}' has wrong category '{item.category}' (expected '{expected_cat}')."
                    )
            if items and status != "detected":
                raise ValueError(
                    f"category_statuses.{field_name} must be 'detected' when {field_name} is non-empty (got '{status}')."
                )
            if not items and status == "detected":
                raise ValueError(
                    f"category_statuses.{field_name} cannot be 'detected' when {field_name} is empty; use not_detected/insufficient_data/not_investigated/source_unavailable."
                )
        return self

    def all_findings(self) -> list[MedicalFinding]:
        return (
            self.drug_interactions
            + self.absolute_contraindications
            + self.relative_contraindications
            + self.individual_risk_factors
            + self.allergy_risks
            + self.ingredient_duplications
            + self.data_insufficiencies
        )


# --- Compact LLM-Facing Synthesis Schema (v2.1) ---


class CompactEvidenceRef(BaseModel):
    """Minimal evidence reference generated by LLM; metadata is hydrated from EvidenceStore."""

    evidence_id: str = Field(..., min_length=2, description="EvidenceStore ID such as EV-001.")
    quote: str = Field(..., min_length=3, description="Verbatim sequential quote from that EV-xxx snippet.")

    @field_validator("evidence_id", "quote")
    @classmethod
    def _not_blank(cls, v: str, info: Any) -> str:
        return _require_non_empty(v, info.field_name)


class CompactMedicalFinding(BaseModel):
    """Compact medical finding generated by LLM without repeating URLs, titles, SETIDs, or PMIDs."""

    category: FindingCategory
    title: str = Field(..., min_length=2)
    related_drugs_or_substances: list[str] = Field(..., min_length=1)
    clinical_significance: ClinicalSignificance
    description: str = Field(..., min_length=3)
    rationale: str = Field(..., min_length=3)
    potential_consequences: str = Field(..., min_length=3)
    applicable_patient_data: list[str] = Field(..., min_length=1)
    supporting_evidence: list[CompactEvidenceRef] = Field(default_factory=list)
    evidence_sufficiency: EvidenceSufficiency
    contraindication_condition_from_label: str | None = None
    confirmed_patient_condition: str | None = None

    @field_validator("title", "description", "rationale", "potential_consequences")
    @classmethod
    def _non_empty_text(cls, v: str, info: Any) -> str:
        return _require_non_empty(v, info.field_name)

    @field_validator("related_drugs_or_substances", "applicable_patient_data")
    @classmethod
    def _non_empty_list_items(cls, v: list[str], info: Any) -> list[str]:
        cleaned = [item.strip() for item in v if item and item.strip()]
        if not cleaned:
            raise ValueError(f"List '{info.field_name}' must contain at least one non-empty entry.")
        return cleaned

    @model_validator(mode="after")
    def _validate_category_rules(self) -> CompactMedicalFinding:
        if self.category in ("absolute_contraindication", "relative_contraindication"):
            if not (self.contraindication_condition_from_label or "").strip():
                raise ValueError(
                    "Contraindications must specify 'contraindication_condition_from_label'."
                )
            if not (self.confirmed_patient_condition or "").strip():
                raise ValueError(
                    "Contraindications must specify 'confirmed_patient_condition' matching patient input."
                )
        if self.category != "data_insufficiency" and not self.supporting_evidence:
            raise ValueError(
                f"Finding '{self.title}' ({self.category}) must cite at least one supporting_evidence item (evidence_id + quote)."
            )
        return self


class CompactConclusionDraft(BaseModel):
    """Compact LLM output schema for Stage 3 Synthesis, later hydrated into strict ClinicalConclusion."""

    findings: list[CompactMedicalFinding] = Field(default_factory=list)
    empty_category_statuses: CategoryStatuses = Field(default_factory=CategoryStatuses)
    overall_clinical_significance: ClinicalSignificance
    summary_rationale: str = Field(..., min_length=5)
    unexplored_questions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(..., min_length=1)
    insufficient_evidence: bool = False

    @field_validator("summary_rationale")
    @classmethod
    def _non_empty_summary(cls, v: str) -> str:
        return _require_non_empty(v, "summary_rationale")

    @field_validator("limitations")
    @classmethod
    def _non_empty_limitations(cls, v: list[str]) -> list[str]:
        cleaned = [x.strip() for x in v if x and x.strip()]
        if not cleaned:
            raise ValueError("'limitations' must contain at least one non-empty item.")
        return cleaned


# --- Stage 4: Critic & Multi-Level Verification ---


class CriticIssue(BaseModel):
    """Single issue identified by Stage 4 LLM critic review."""

    issue_type: Literal[
        "unsupported_claim",
        "false_contraindication",
        "patient_data_substitution",
        "group_stat_misapplication",
        "logical_contradiction",
        "irrelevant_quote",
        "insufficient_evidence",
        "overconfident_conclusion",
    ]
    severity: Literal["high", "medium", "low"]
    target_finding_title: str = ""
    explanation: str
    suggested_fix: str = ""


class CriticReview(BaseModel):
    """Structured output from Stage 4 LLM critical verification."""

    approved: bool
    level_4_medical_relevance_passed: bool
    level_5_patient_consistency_passed: bool
    issues: list[CriticIssue] = Field(default_factory=list)
    summary: str = ""
    not_independent_medical_expertise_notice: str = (
        "Проверка выполнена языковой моделью того же семейства и не является независимой медицинской экспертизой."
    )


VerificationLevelStatus = Literal["passed", "failed", "skipped"]


class VerificationLevelResult(BaseModel):
    """Outcome of a single verification level."""

    level: int
    name: str
    status: VerificationLevelStatus
    details: list[str] = Field(default_factory=list)


class MultiLevelVerificationReport(BaseModel):
    """5-level verification report replacing shallow ID-only checking."""

    overall_status: Literal["verified", "incomplete_verification", "failed"]
    level_1_structural: VerificationLevelResult
    level_2_sources: VerificationLevelResult
    level_3_quotes: VerificationLevelResult
    level_4_medical_relevance: VerificationLevelResult
    level_5_patient_consistency: VerificationLevelResult

    verified_source_ids: list[str] = Field(default_factory=list)
    unfetched_search_only_ids: list[str] = Field(default_factory=list)
    nonexistent_source_ids: list[str] = Field(default_factory=list)
    url_mismatches: list[str] = Field(default_factory=list)

    verified_quotes_count: int = 0
    missing_quotes: list[str] = Field(default_factory=list)
    wrong_document_attributions: list[str] = Field(default_factory=list)

    unsupported_patient_claims: list[str] = Field(default_factory=list)
    irrelevant_evidence_issues: list[str] = Field(default_factory=list)
    ungrounded_percentages: list[str] = Field(default_factory=list)
    unsafe_claim_without_evidence: bool = False
    critic_review: CriticReview | None = None
    warnings: list[str] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.overall_status == "verified"


# --- Telemetry & Run Result ---


class ToolCallLog(BaseModel):
    """Telemetry for a single tool invocation."""

    stage: str = "evidence_collection"
    iteration: int
    tool_name: str
    arguments: dict[str, Any]
    status: Literal[
        "OK",
        "CACHED",
        "ERROR",
        "DUPLICATE_SKIPPED",
        "BLOCKED_SECURITY",
        "INVALID_ARGS",
        "BUDGET_SKIPPED",
    ]
    found_documents: list[str] = Field(default_factory=list)
    response_chars: int = 0
    cache_hit: bool = False
    is_repeat_call: bool = False
    tool_latency_ms: float = 0.0
    error_message: str | None = None


class LLMCallTelemetry(BaseModel):
    """Detailed telemetry for one LLM call across any stage."""

    stage: Literal["planning", "evidence_collection", "synthesis", "json_repair", "critic"]
    iteration: int
    model: str
    max_tokens_requested: int | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    reasoning_tokens: int | None = None
    cached_tokens: int | None = None
    latency_sec: float = 0.0
    tokens_per_sec: float | None = None
    finish_reason: str | None = None
    context_tokens_used: int = 0
    context_limit: int = 32768
    context_utilization_ratio: float = 0.0
    tool_calls_count: int = 0
    raw_response_text: str = ""
    reasoning_content: str | None = None
    request_params: dict[str, Any] = Field(default_factory=dict)
    raw_api_response: dict[str, Any] = Field(default_factory=dict)


class StageTiming(BaseModel):
    """Duration of each pipeline stage."""

    planning_sec: float = 0.0
    evidence_collection_sec: float = 0.0
    synthesis_sec: float = 0.0
    verification_and_critic_sec: float = 0.0


class AgentRunResult(BaseModel):
    """Complete output and telemetry of a v2.1 analysis run."""

    run_id: str
    harness_version: str = "2.1.0"
    scenario_id: str
    model_id: str
    status: Literal[
        "completed",
        "incomplete_verification",
        "limited_context",
        "budget_exhausted_synthesized",
        "error",
        "timeout",
    ]
    research_plan: ResearchPlan | None = None
    conclusion: ClinicalConclusion | None = None
    verification: MultiLevelVerificationReport | None = None

    iterations_completed: int = 0
    total_tool_calls: int = 0
    unique_tool_calls: int = 0
    duplicate_tool_calls: int = 0
    cached_tool_calls: int = 0
    documents_fetched_count: int = 0
    evidence_snippets_count: int = 0
    json_repair_attempts: int = 0
    critic_revisions_count: int = 0
    contradictions_detected_count: int = 0

    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    total_reasoning_tokens: int | None = None
    total_cached_tokens: int | None = None
    max_context_tokens: int = 0
    max_context_utilization_ratio: float = 0.0
    avg_tokens_per_sec: float | None = None

    total_elapsed_sec: float = 0.0
    stage_timings: StageTiming = Field(default_factory=StageTiming)
    errors_count: int = 0
    error_message: str | None = None

    llm_calls: list[LLMCallTelemetry] = Field(default_factory=list)
    tool_calls: list[ToolCallLog] = Field(default_factory=list)
    raw_model_responses: list[dict[str, Any]] = Field(default_factory=list)
