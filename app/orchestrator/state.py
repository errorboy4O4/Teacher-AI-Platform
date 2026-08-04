"""The single object threaded through every stage."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

from app.rag.retriever import Retriever
from app.schemas.document import ParsedDocument
from app.schemas.knowledge import Classification, KnowledgeBase
from app.schemas.package import Citation, RunManifest, ValidationReport
from app.schemas.teaching import (
    ActivitySet, Assessment, GapAnalysis, PeriodContent, TeachingPlan,
)


@dataclass
class TeachingPreferences:
    """The small set of clarifying questions the FAQ permits asking up front.

    All optional. When left blank the planner infers them from the document,
    which is the behaviour the brief actually rewards.
    """

    grade_override: Optional[str] = None
    period_length_minutes: Optional[int] = None
    max_periods: Optional[int] = None
    teaching_style: Optional[str] = None      # e.g. "activity-first", "lecture"
    class_size: Optional[int] = None
    resource_level: str = "standard"           # low | standard | well_equipped
    language: str = "en"
    curriculum_board: str = "generic"
    focus_note: Optional[str] = None

    def as_prompt_block(self) -> str:
        rows = [
            ("Grade (teacher override)", self.grade_override),
            ("Period length (minutes)", self.period_length_minutes),
            ("Maximum periods available", self.max_periods),
            ("Preferred teaching style", self.teaching_style),
            ("Class size", self.class_size),
            ("Classroom resource level", self.resource_level),
            ("Output language", self.language),
            ("Curriculum board", self.curriculum_board),
            ("Teacher's focus note", self.focus_note),
        ]
        given = [f"- {k}: {v}" for k, v in rows if v not in (None, "", "generic")]
        if not given:
            return "No teacher constraints supplied - infer everything from the document."
        return "Teacher-supplied constraints (respect these):\n" + "\n".join(given)


@dataclass
class PipelineState:
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    source_path: str = ""
    declared_profile: str = "unknown"
    prefs: TeachingPreferences = field(default_factory=TeachingPreferences)

    document: Optional[ParsedDocument] = None
    retriever: Optional[Retriever] = None
    classification: Optional[Classification] = None
    knowledge: Optional[KnowledgeBase] = None
    plan: Optional[TeachingPlan] = None
    classroom_content: list[PeriodContent] = field(default_factory=list)
    activities: ActivitySet = field(default_factory=ActivitySet)
    assessment: Assessment = field(default_factory=Assessment)
    gaps: GapAnalysis = field(default_factory=GapAnalysis)
    validation: ValidationReport = field(default_factory=ValidationReport)

    citations: dict[str, list[Citation]] = field(default_factory=dict)
    manifest: RunManifest = field(default_factory=lambda: RunManifest(run_id=""))
    errors: list[str] = field(default_factory=list)
    artifacts: dict[str, Any] = field(default_factory=dict)

    def cite(self, key: str, citations: list[Citation]) -> None:
        """Record which source chunks grounded a given artifact."""
        if citations:
            self.citations.setdefault(key, []).extend(citations)
