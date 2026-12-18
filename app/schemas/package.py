"""Stage 9 + Stage 10: validation report and the final package."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Optional

from pydantic import AliasChoices, Field

from app.schemas.base import TKPModel
from app.schemas.document import DocumentMetadata
from app.schemas.knowledge import Classification, KnowledgeBase
from app.schemas.teaching import (
    Assessment, ActivitySet, GapAnalysis, PeriodContent, TeachingPlan,
)


class Citation(TKPModel):
    """A pointer from generated content back into the primary source."""

    citation_id: str
    chunk_id: str
    section_id: Optional[str] = None
    section_title: Optional[str] = None
    page: Optional[int] = None
    quote: str = ""
    relevance: float = 0.0


Severity = Literal["info", "warning", "error"]


class ValidationIssue(TKPModel):
    check: str
    severity: Severity
    message: str
    location: Optional[str] = None
    evidence: Optional[str] = None


class ValidationReport(TKPModel):
    passed: bool = True
    schema_valid: bool = True
    topical_grounding_score: float = Field(
        default=0.0,
        # Packages written before the rename still load.
        validation_alias=AliasChoices("topical_grounding_score", "faithfulness_score"),
        description="Mean max cosine similarity of generated factual claims to the source "
                    "corpus. Topical overlap only - it does not measure truth.",
    )
    flagged_claims: list[dict[str, Any]] = Field(default_factory=list)
    coverage: dict[str, float] = Field(default_factory=dict)
    issues: list[ValidationIssue] = Field(default_factory=list)

    def add(self, check: str, severity: Severity, message: str,
            location: str | None = None, evidence: str | None = None) -> None:
        self.issues.append(
            ValidationIssue(check=check, severity=severity, message=message,
                            location=location, evidence=evidence)
        )
        if severity == "error":
            self.passed = False

    @property
    def error_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "warning")


class StageTiming(TKPModel):
    stage: str
    seconds: float
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0      # includes hidden thinking tokens, as billed
    cached: int = 0


class RunManifest(TKPModel):
    run_id: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    model: str = Field(default="", description="Model(s) that answered, most used first")
    models_used: dict[str, int] = Field(
        default_factory=dict,
        description="Requests answered per model, including fallbacks and cache hits",
    )
    embedding_backend: str = ""
    orchestrator: str = ""
    stage_timings: list[StageTiming] = Field(default_factory=list)
    total_seconds: float = 0.0
    estimated_cost_usd: Optional[float] = Field(
        default=None,
        description="None when LLM_PRICE_IN / LLM_PRICE_OUT are not configured",
    )
    stubbed_features: list[str] = Field(default_factory=list)


class TeacherKnowledgePackage(TKPModel):
    """The deliverable. One JSON file a teacher (or an LMS) can consume."""

    tkp_version: str = "1.0"
    run: RunManifest
    document: DocumentMetadata
    classification: Classification
    knowledge: KnowledgeBase
    teaching_plan: TeachingPlan
    classroom_content: list[PeriodContent] = Field(default_factory=list)
    activities: ActivitySet = Field(default_factory=ActivitySet)
    assessment: Assessment = Field(default_factory=Assessment)
    gap_analysis: GapAnalysis = Field(default_factory=GapAnalysis)
    citations: dict[str, list[Citation]] = Field(
        default_factory=dict,
        description="stage/artifact key -> citations used to ground it",
    )
    validation: ValidationReport = Field(default_factory=ValidationReport)
