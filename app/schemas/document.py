"""Stage 1 output: a structure-preserving representation of the source doc."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import Field

from app.schemas.base import TKPModel

ContentProfile = Literal[
    "mostly_text",
    "text_with_tables",
    "text_with_figures",
    "text_with_equations",
    "scanned",
    "unknown",
]


class Table(TKPModel):
    table_id: str
    page: Optional[int] = None
    section_id: Optional[str] = None
    caption: Optional[str] = None
    rows: list[list[str]] = Field(default_factory=list)

    def to_text(self) -> str:
        head = f"[TABLE {self.table_id}] {self.caption or ''}".strip()
        body = "\n".join(" | ".join(c for c in row) for row in self.rows)
        return f"{head}\n{body}"


class Figure(TKPModel):
    figure_id: str
    page: Optional[int] = None
    caption: Optional[str] = None
    kind: Literal["image", "diagram", "chart", "map", "unknown"] = "unknown"


class Section(TKPModel):
    """A heading-delimited span of the document.

    ``section_id`` is the anchor used by every downstream citation, so it must
    be stable across a run.
    """

    section_id: str
    title: str
    level: int = 1
    text: str = ""
    page_start: Optional[int] = None
    page_end: Optional[int] = None

    @property
    def word_count(self) -> int:
        return len(self.text.split())


class DocumentMetadata(TKPModel):
    filename: str
    file_type: Literal["pdf", "docx", "pptx", "txt", "md"]
    page_count: int = 0
    word_count: int = 0
    has_embedded_images: bool = False
    has_tables: bool = False
    equation_density: float = 0.0
    detected_profile: ContentProfile = "unknown"
    parser_used: str = "unknown"
    title: Optional[str] = None


class ParsedDocument(TKPModel):
    doc_id: str
    metadata: DocumentMetadata
    sections: list[Section] = Field(default_factory=list)
    tables: list[Table] = Field(default_factory=list)
    figures: list[Figure] = Field(default_factory=list)

    @property
    def full_text(self) -> str:
        parts: list[str] = []
        for s in self.sections:
            parts.append(f"{'#' * max(1, s.level)} {s.title}\n{s.text}")
        for t in self.tables:
            parts.append(t.to_text())
        return "\n\n".join(parts)

    def section_by_id(self, section_id: str) -> Optional[Section]:
        return next((s for s in self.sections if s.section_id == section_id), None)
