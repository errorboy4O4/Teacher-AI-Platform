"""Stage 2 + Stage 3 output: what the document *teaches*.

Every extracted item carries ``source_section_ids`` and ``source_quote``. That
is the backbone of the traceability bonus: nothing enters the knowledge base
without a pointer back into the primary source.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import Field, field_validator

from app.schemas.base import TKPModel

Difficulty = Literal["foundational", "intermediate", "advanced"]


class Grounded(TKPModel):
    """Mixin-ish base for anything that must be traceable to the source."""

    source_section_ids: list[str] = Field(default_factory=list)
    source_quote: Optional[str] = Field(
        default=None,
        description="Verbatim span from the source document supporting this item.",
    )


class Classification(TKPModel):
    subject: str
    sub_discipline: Optional[str] = None
    grade: str = Field(description="e.g. 'Class 9' or 'Grade 11'")
    grade_confidence: float = 0.5
    difficulty: Difficulty = "intermediate"
    topic: str
    chapter: Optional[str] = None
    category: str = Field(
        default="textbook_chapter",
        description="textbook_chapter | research_paper | lecture_notes | slides | other",
    )
    language: str = "en"
    domain_type: Literal["stem", "humanities", "language", "mixed"] = "mixed"
    rationale: str = ""

    @field_validator("grade_confidence")
    @classmethod
    def _clamp(cls, v: float) -> float:
        return max(0.0, min(1.0, v))


class Concept(Grounded):
    name: str
    explanation: str
    depth: Literal["core", "supporting", "enrichment"] = "core"
    prerequisite_concepts: list[str] = Field(default_factory=list)


class Definition(Grounded):
    term: str
    definition: str


class Formula(Grounded):
    name: str
    expression: str
    variables: dict[str, str] = Field(default_factory=dict)
    conditions: Optional[str] = None


class WorkedExample(Grounded):
    title: str
    problem: str
    solution_outline: str


class Misconception(Grounded):
    statement: str = Field(description="What students wrongly believe.")
    correction: str
    why_it_happens: Optional[str] = None


class KnowledgeBase(TKPModel):
    learning_objectives: list[str] = Field(default_factory=list)
    prerequisites: list[str] = Field(default_factory=list)
    concepts: list[Concept] = Field(default_factory=list)
    definitions: list[Definition] = Field(default_factory=list)
    formulae: list[Formula] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    examples: list[WorkedExample] = Field(default_factory=list)
    applications: list[str] = Field(default_factory=list)
    misconceptions: list[Misconception] = Field(default_factory=list)

    @property
    def concept_names(self) -> list[str]:
        return [c.name for c in self.concepts]

    def grounding_corpus(self) -> list[str]:
        """Text used as the reference set for the Stage 9 topical grounding check."""
        out: list[str] = []
        out += [f"{c.name}: {c.explanation}" for c in self.concepts]
        out += [f"{d.term}: {d.definition}" for d in self.definitions]
        out += [f"{f.name}: {f.expression}" for f in self.formulae]
        out += [f"{e.title}: {e.problem} {e.solution_outline}" for e in self.examples]
        out += list(self.applications)
        out += [q for item in (self.concepts + self.definitions + self.formulae)
                if (q := item.source_quote)]
        return [t for t in out if t and t.strip()]
