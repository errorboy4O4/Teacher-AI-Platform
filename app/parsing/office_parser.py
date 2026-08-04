from __future__ import annotations

from pathlib import Path

from app.parsing.common import build_sections, equation_density
from app.schemas.document import DocumentMetadata, ParsedDocument, Section, Table


def parse_docx(path: Path, doc_id: str) -> ParsedDocument:
    import docx

    d = docx.Document(str(path))
    lines: list[tuple[str, int | None]] = []
    for p in d.paragraphs:
        txt = p.text.strip()
        if not txt:
            continue
        style = (p.style.name or "").lower()
        if style.startswith("heading"):
            level = int(style.replace("heading", "").strip() or 1)
            lines.append(("#" * min(level, 6) + " " + txt, None))
        elif style == "title":
            lines.append(("# " + txt, None))
        else:
            lines.append((txt, None))

    tables: list[Table] = []
    for i, t in enumerate(d.tables, start=1):
        rows = [[c.text.strip() for c in r.cells] for r in t.rows]
        if len(rows) >= 2:
            tables.append(Table(table_id=f"t{i:03d}", rows=rows))

    sections = build_sections(lines)
    full = "\n".join(l for l, _ in lines)
    meta = DocumentMetadata(
        filename=path.name, file_type="docx", page_count=1,
        word_count=len(full.split()), has_tables=bool(tables),
        equation_density=equation_density(full), parser_used="python-docx",
        title=sections[0].title if sections else path.stem,
    )
    return ParsedDocument(doc_id=doc_id, metadata=meta, sections=sections, tables=tables)


def parse_pptx(path: Path, doc_id: str) -> ParsedDocument:
    from pptx import Presentation

    prs = Presentation(str(path))
    sections: list[Section] = []
    all_text: list[str] = []
    has_images = False

    for idx, slide in enumerate(prs.slides, start=1):
        title = ""
        body: list[str] = []
        for shape in slide.shapes:
            if shape.shape_type == 13:  # PICTURE
                has_images = True
            if not shape.has_text_frame:
                continue
            txt = shape.text_frame.text.strip()
            if not txt:
                continue
            if not title and shape == slide.shapes.title:
                title = txt
            else:
                body.append(txt)
        joined = "\n".join(body)
        all_text.append(joined)
        sections.append(
            Section(
                section_id=f"s{idx:03d}",
                title=title or f"Slide {idx}",
                level=1,
                text=joined,
                page_start=idx,
                page_end=idx,
            )
        )

    full = "\n".join(all_text)
    meta = DocumentMetadata(
        filename=path.name, file_type="pptx", page_count=len(sections),
        word_count=len(full.split()), has_embedded_images=has_images,
        equation_density=equation_density(full), parser_used="python-pptx",
        title=sections[0].title if sections else path.stem,
    )
    return ParsedDocument(doc_id=doc_id, metadata=meta, sections=sections)
