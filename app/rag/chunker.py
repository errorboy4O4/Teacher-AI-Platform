"""Structure-aware chunking.

Chunks never cross a section boundary. That is the whole trick behind cheap,
honest citations: a chunk inherits exactly one ``section_id`` / page range, so
any retrieved chunk can be turned into a citation with a real anchor without a
second lookup or an LLM guess.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from app.config import settings
from app.schemas.document import ParsedDocument


@dataclass
class Chunk:
    chunk_id: str
    text: str
    section_id: Optional[str] = None
    section_title: Optional[str] = None
    page: Optional[int] = None
    kind: str = "prose"          # prose | table
    meta: dict = field(default_factory=dict)

    def snippet(self, limit: int = 240) -> str:
        t = " ".join(self.text.split())
        return t if len(t) <= limit else t[: limit - 1].rstrip() + "\u2026"


def _split_words(text: str, target: int, overlap: int) -> list[str]:
    if target <= 0:
        raise ValueError("Chunk size must be positive.")
    overlap = max(0, min(overlap, target - 1))
    words = text.split()
    if len(words) <= target:
        return [text] if words else []
    out: list[str] = []
    step = max(1, target - overlap)
    for start in range(0, len(words), step):
        piece = words[start : start + target]
        if len(piece) < min(30, target) and out:
            out[-1] = out[-1] + " " + " ".join(piece[overlap:])
            break
        out.append(" ".join(piece))
        if start + target >= len(words):
            break
    return out


def chunk_document(
    doc: ParsedDocument,
    *,
    target_words: int | None = None,
    overlap_words: int | None = None,
) -> list[Chunk]:
    target = target_words or settings.chunk_target_words
    overlap = settings.chunk_overlap_words if overlap_words is None else overlap_words
    chunks: list[Chunk] = []

    for section in doc.sections:
        body = section.text.strip()
        if not body:
            continue
        for piece in _split_words(body, target, overlap):
            chunks.append(
                Chunk(
                    chunk_id=f"c{len(chunks) + 1:04d}",
                    # Prefixing the heading gives lexical retrievers the
                    # section name for free and improves topical matching.
                    text=f"{section.title}\n{piece}",
                    section_id=section.section_id,
                    section_title=section.title,
                    page=section.page_start,
                )
            )

    for table in doc.tables:
        chunks.append(
            Chunk(
                chunk_id=f"c{len(chunks) + 1:04d}",
                text=table.to_text(),
                section_id=table.section_id,
                section_title=table.caption or f"Table {table.table_id}",
                page=table.page,
                kind="table",
            )
        )
    return chunks
