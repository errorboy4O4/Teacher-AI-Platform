from __future__ import annotations

from pathlib import Path

from app.parsing.common import build_sections, equation_density
from app.schemas.document import DocumentMetadata, ParsedDocument


def parse_text(path: Path, doc_id: str) -> ParsedDocument:
    raw = path.read_text(encoding="utf-8", errors="replace")
    sections = build_sections([(ln, None) for ln in raw.splitlines()])
    meta = DocumentMetadata(
        filename=path.name,
        file_type="md" if path.suffix.lower() == ".md" else "txt",
        page_count=max(1, raw.count("\f") + 1),
        word_count=len(raw.split()),
        equation_density=equation_density(raw),
        parser_used="plaintext",
        title=sections[0].title if sections else path.stem,
    )
    return ParsedDocument(doc_id=doc_id, metadata=meta, sections=sections)
