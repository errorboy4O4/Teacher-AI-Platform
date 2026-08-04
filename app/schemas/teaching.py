"""Stages 4-8: the pedagogical layer.

Design note for the interview: period count and length are *fields the planner
fills in*, never constants in the code. The only thing the system enforces is
that total instructional time is internally consistent.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import Field, computed_field

from app.schemas.base import TKPModel

BloomLevel = Literal[
    "remember", "understand", "apply", "analyze", "evaluate", "create"
]


# --------------------------------------------------------------------------
# Stage 4 - Teaching Planner
# --------------------------------------------------------------------------
class Period(TKPModel):
    period_number: int
    title: str
    duration_minutes: int = Field(ge=15, le=120)
    objectives: list[str] = Field(default_factory=list)
    concepts_covered: list[str] = Field(default_factory=list)
    bloom_focus: BloomLevel = "understand"
    pedagogical_strategy: str = Field(
        default="",
        description="e.g. 'concrete-to-abstract via demonstration then formalism'",
    )
    rationale: str = ""


class TeachingPlan(TKPModel):
    period_count: int
    default_period_minutes: int
    periods: list[Period] = Field(default_factory=list)
    sequencing_rationale: str = ""
    pacing_notes: str = ""
    prerequisite_recap_needed: list[str] = Field(default_factory=list)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_minutes(self) -> int:
        return sum(p.duration_minutes for p in self.periods)


# --------------------------------------------------------------------------
# Stage 5 - Classroom Content
# --------------------------------------------------------------------------
class CheckpointQuestion(TKPModel):
    question: str
    expected_answer: str
    timing: str = Field(default="mid-period", description="when to ask it")
    if_students_struggle: Optional[str] = None


class PeriodContent(TKPModel):
    period_number: int
    entry_ticket: str = Field(description="3-5 minute warm-up that activates prior knowledge")
    teacher_script: str = Field(description="What the teacher actually says/does, in sequence")
    blackboard_notes: list[str] = Field(
        default_factory=list,
        description="Board-ready lines, in the order they should be written",
    )
    classroom_activity_ref: Optional[str] = None
    checkpoint_questions: list[CheckpointQuestion] = Field(default_factory=list)
    exit_ticket: str = ""
    homework: str = ""
    mentor_moment: str = Field(
        default="",
        description="Short motivational anecdote tied to the topic",
    )
    teaching_aids: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------
# Stage 6 - Activities
# --------------------------------------------------------------------------
ActivityKind = Literal[
    "demonstration", "experiment", "role_play", "group_discussion", "debate",
    "think_pair_share", "case_study", "field_observation", "simulation",
    "problem_set", "creative_writing", "map_work", "source_analysis",
]


class Activity(TKPModel):
    activity_id: str
    period_number: int
    title: str
    kind: ActivityKind
    duration_minutes: int = Field(ge=3, le=90)
    grouping: Literal["individual", "pairs", "small_group", "whole_class"] = "small_group"
    materials_needed: list[str] = Field(default_factory=list)
    teacher_instructions: list[str] = Field(default_factory=list)
    student_task: str = ""
    success_criteria: list[str] = Field(default_factory=list)
    low_resource_variant: Optional[str] = Field(
        default=None,
        description="Fallback if the listed materials are unavailable",
    )
    concepts_reinforced: list[str] = Field(default_factory=list)


class ActivitySet(TKPModel):
    activities: list[Activity] = Field(default_factory=list)


# --------------------------------------------------------------------------
# Stage 7 - Assessment
# --------------------------------------------------------------------------
ItemType = Literal["mcq", "short_answer", "long_answer", "numerical", "source_based"]


class AssessmentItem(TKPModel):
    item_id: str
    item_type: ItemType
    question: str
    options: list[str] = Field(default_factory=list)
    answer_key: str = ""
    marks: int = 1
    bloom_level: BloomLevel = "understand"
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    rubric: list[str] = Field(default_factory=list)
    concepts_tested: list[str] = Field(default_factory=list)
    solution_steps: Optional[str] = None


class Assessment(TKPModel):
    title: str = "Chapter Assessment"
    total_marks: int = 0
    suggested_duration_minutes: int = 40
    items: list[AssessmentItem] = Field(default_factory=list)
    formative_items: list[AssessmentItem] = Field(
        default_factory=list,
        description="Quick in-class checks, separate from the graded paper",
    )
    marking_guidance: str = ""


# --------------------------------------------------------------------------
# Stage 8 - Learning Gap Analysis
# --------------------------------------------------------------------------
class LearningGap(TKPModel):
    gap_id: str
    misconception: str
    severity: Literal["low", "medium", "high"] = "medium"
    why_it_happens: str = ""
    diagnostic_question: str = ""
    diagnostic_answer: str = ""
    tell_tale_signs: list[str] = Field(default_factory=list)
    remedial_action: str = ""
    remediation_time_minutes: int = 10
    related_concepts: list[str] = Field(default_factory=list)


class GapAnalysis(TKPModel):
    gaps: list[LearningGap] = Field(default_factory=list)
    prerequisite_risks: list[str] = Field(default_factory=list)
