"""Heading detection + section assembly shared by all parsers."""

from __future__ import annotations

import re
from typing import Iterable

from app.schemas.document import Section

# NCERT-style numbering ("5.2 Photosynthesis"), ALL-CAPS headings, and
# markdown headings all show up in the corpora this system targets.
_NUMBERED = re.compile(r"^\s{0,6}(\d{1,2}(?:\.\d{1,2}){0,3})[.)]?\s+(\S.{0,90})$")
_MARKDOWN = re.compile(r"^\s{0,3}(#{1,6})\s+(\S.*)$")
_ALLCAPS = re.compile(r"^\s{0,6}([A-Z][A-Z0-9 ,'&()\-/]{4,70})\s*$")
_KEYWORD = re.compile(
    r"^\s{0,6}(abstract|introduction|summary|conclusion|exercises?|questions?|"
    r"activity\s*\d*|do\s+you\s+know|key\s*words?|glossary|references?|"
    r"what\s+you\s+have\s+learnt|let\s+us\s+\w+)\b.{0,60}$",
    re.IGNORECASE,
)

_EQUATION_HINT = re.compile(r"[=∑∫√±×÷≈≤≥]|\b\d+\s*[/^]\s*\d+|\\frac|_\{|\^\{")


def classify_heading(line: str) -> tuple[bool, int]:
    """Return (is_heading, level)."""
    stripped = line.strip()
    if not stripped or len(stripped) > 110:
        return False, 0
    if stripped.endswith((".", ";", ",")) and not _MARKDOWN.match(stripped):
        return False, 0

    if m := _MARKDOWN.match(stripped):
        return True, len(m.group(1))
    if m := _NUMBERED.match(stripped):
        return True, min(4, m.group(1).count(".") + 1)
    # ALL-CAPS is checked before the keyword list: capitalisation signals a
    # more prominent heading than the same word in title case would.
    if _ALLCAPS.match(stripped) and len(stripped.split()) <= 10:
        return True, 1
    if _KEYWORD.match(stripped):
        return True, 2
    return False, 0


def equation_density(text: str) -> float:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return 0.0
    hits = sum(1 for ln in lines if _EQUATION_HINT.search(ln))
    return round(hits / len(lines), 4)


def build_sections(
    lines: Iterable[tuple[str, int | None]],
    *,
    prefix: str = "s",
    fallback_title: str = "Document Body",
) -> list[Section]:
    """Fold ``(line, page)`` pairs into heading-delimited sections."""
    sections: list[Section] = []
    buf: list[str] = []
    cur_title, cur_level = fallback_title, 1
    cur_start: int | None = None
    cur_page: int | None = None

    def flush() -> None:
        nonlocal buf
        body = "\n".join(buf).strip()
        if not body and not sections:
            return
        if not body and sections:
            buf = []
            return
        sections.append(
            Section(
                section_id=f"{prefix}{len(sections) + 1:03d}",
                title=cur_title,
                level=cur_level,
                text=body,
                page_start=cur_start,
                page_end=cur_page,
            )
        )
        buf = []

    for line, page in lines:
        if cur_start is None:
            cur_start = page
        cur_page = page if page is not None else cur_page
        is_head, level = classify_heading(line)
        if is_head:
            flush()
            cur_title = line.strip().lstrip("#").strip()
            cur_level = level
            cur_start = page
        else:
            buf.append(line)
    flush()

    # Merge tiny orphan sections into the previous one - heading detection is
    # heuristic and a 6-word "section" is almost always a false positive.
    merged: list[Section] = []
    for s in sections:
        if merged and s.word_count < 25 and merged[-1].word_count > 40:
            prev = merged[-1]
            prev.text = f"{prev.text}\n\n{s.title}\n{s.text}".strip()
            prev.page_end = s.page_end or prev.page_end
        else:
            merged.append(s)
    for i, s in enumerate(merged, start=1):
        s.section_id = f"{prefix}{i:03d}"
    return merged
