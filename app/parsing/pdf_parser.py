"""PDF parsing.

Two tiers, chosen by the router:

  * ``fast``     - PyMuPDF raw text. Near-zero cost, good on born-digital text.
  * ``layout``   - pdfplumber, which also recovers table grids and is more
                   faithful on multi-column / boxed NCERT layouts.

Scanned PDFs are *detected and reported*, not OCR'd - see README "Not built".
"""

from __future__ import annotations

import logging
from pathlib import Path

from app.parsing.common import build_sections, equation_density
from app.schemas.document import DocumentMetadata, Figure, ParsedDocument, Table

log = logging.getLogger("tkp.parse.pdf")


def _pymupdf_pages(path: Path) -> tuple[list[tuple[str, int]], int, bool]:
    import fitz

    lines: list[tuple[str, int]] = []
    has_images = False
    with fitz.open(path) as doc:
        page_count = doc.page_count
        for pno, page in enumerate(doc, start=1):
            if page.get_images(full=True):
                has_images = True
            for ln in page.get_text("text").splitlines():
                lines.append((ln, pno))
    return lines, page_count, has_images


def _plumber_tables(path: Path) -> list[Table]:
    try:
        import pdfplumber
    except ImportError:  # optional dependency
        log.info("pdfplumber unavailable; skipping table extraction")
        return []

    tables: list[Table] = []
    with pdfplumber.open(str(path)) as pdf:
        for pno, page in enumerate(pdf.pages, start=1):
            for raw in page.extract_tables() or []:
                rows = [[(c or "").strip() for c in row] for row in raw if any(row)]
                if len(rows) < 2:
                    continue
                tables.append(
                    Table(table_id=f"t{len(tables) + 1:03d}", page=pno, rows=rows)
                )
    return tables


def parse_pdf(path: Path, doc_id: str, tier: str = "fast") -> ParsedDocument:
    lines, page_count, has_images = _pymupdf_pages(path)
    text = "\n".join(ln for ln, _ in lines)

    tables: list[Table] = []
    parser_used = "pymupdf"
    if tier == "layout":
        tables = _plumber_tables(path)
        parser_used = "pymupdf+pdfplumber"

    figures: list[Figure] = []
    if has_images:
        import fitz

        with fitz.open(path) as doc:
            for pno, page in enumerate(doc, start=1):
                for i, _img in enumerate(page.get_images(full=True), start=1):
                    figures.append(
                        Figure(figure_id=f"f{pno}_{i}", page=pno, kind="image")
                    )

    sections = build_sections(lines)
    words = len(text.split())
    meta = DocumentMetadata(
        filename=path.name,
        file_type="pdf",
        page_count=page_count,
        word_count=words,
        has_embedded_images=has_images,
        has_tables=bool(tables),
        equation_density=equation_density(text),
        parser_used=parser_used,
        title=sections[0].title if sections else path.stem,
    )
    return ParsedDocument(
        doc_id=doc_id, metadata=meta, sections=sections, tables=tables, figures=figures
    )
