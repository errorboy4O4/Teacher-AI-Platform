"""Cost-aware parse routing (FAQ item 7).

The user may declare a content profile up front; if they pick "I'm not sure"
we probe the file cheaply and decide. The point is to spend expensive parsing
effort only when the document actually warrants it.

    mostly_text        -> PyMuPDF raw text            (fastest, zero cost)
    text_with_tables   -> + pdfplumber table grids    (slower, still local)
    text_with_figures  -> + figure inventory          (local; captions only)
    text_with_equations-> + equation-aware chunking   (local)
    scanned            -> OCR required                (NOT built; flagged)

Every branch here is local and free. The routing table is where a paid
vision/OCR parser would slot in - the seam exists, the implementation is
deliberately out of scope and declared as such in the README.
"""

from __future__ import annotations

import logging
import uuid
from pathlib import Path

from app.config import settings
from app.parsing.errors import TooManyWords, UnsupportedDocument
from app.parsing.office_guard import check_office_file
from app.parsing.office_parser import parse_docx, parse_pptx
from app.parsing.pdf_parser import parse_pdf
from app.parsing.text_parser import parse_text
from app.schemas.document import ContentProfile, ParsedDocument

log = logging.getLogger("tkp.parse.router")

SUPPORTED = {".pdf", ".docx", ".pptx", ".txt", ".md"}


__all__ = ["SUPPORTED", "TooManyWords", "UnsupportedDocument", "parse_document",
           "profile_document"]


def profile_document(path: Path) -> ContentProfile:
    """Cheap heuristic probe used when the user selects 'I'm not sure'."""
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return "mostly_text"
    if suffix == ".docx":
        return "text_with_tables"
    if suffix == ".pptx":
        return "text_with_figures"
    if suffix != ".pdf":
        return "unknown"

    import fitz

    with fitz.open(path) as doc:
        pages = doc.page_count
        sample = min(pages, 8)
        chars = 0
        images = 0
        for i in range(sample):
            page = doc[i]
            chars += len(page.get_text("text").strip())
            images += len(page.get_images(full=True))

    chars_per_page = chars / max(1, sample)
    if chars_per_page < 120:
        # Almost no extractable text -> the pages are pictures of text.
        return "scanned"

    from app.parsing.common import equation_density

    with fitz.open(path) as doc:
        text = "\n".join(doc[i].get_text("text") for i in range(min(pages, 12)))
    if equation_density(text) > 0.08:
        return "text_with_equations"
    if images / max(1, sample) >= 1.0:
        return "text_with_figures"
    if text.count("|") > 40 or "Table" in text:
        return "text_with_tables"
    return "mostly_text"


def _tier_for(profile: ContentProfile) -> str:
    return "layout" if profile in {"text_with_tables", "text_with_figures"} else "fast"


def parse_document(
    path: str | Path,
    *,
    declared_profile: ContentProfile | str = "unknown",
    doc_id: str | None = None,
) -> ParsedDocument:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise UnsupportedDocument(
            f"{suffix or 'file'} is not supported. Supported: {sorted(SUPPORTED)}"
        )

    if suffix in {".docx", ".pptx"}:
        check_office_file(path)        # before python-docx/pptx: bounds a zip bomb

    doc_id = doc_id or uuid.uuid4().hex[:12]
    profile: ContentProfile = (
        profile_document(path)
        if declared_profile in ("unknown", "", None, "not_sure")
        else declared_profile  # type: ignore[assignment]
    )
    log.info("routing %s as profile=%s", path.name, profile)

    if suffix == ".pdf":
        doc = parse_pdf(path, doc_id, tier=_tier_for(profile))
    elif suffix == ".docx":
        doc = parse_docx(path, doc_id)
    elif suffix == ".pptx":
        doc = parse_pptx(path, doc_id)
    else:
        doc = parse_text(path, doc_id)

    doc.metadata.detected_profile = profile

    if profile == "scanned" and doc.metadata.word_count < 200:
        raise UnsupportedDocument(
            "This looks like a scanned or image-only PDF. OCR is not implemented "
            "in this build (documented as future work). Please upload a file "
            "whose text can be selected."
        )
    if not doc.sections:
        raise UnsupportedDocument("No extractable text found in the document.")
    cap = settings.max_document_words
    if cap and doc.metadata.word_count > cap:
        raise TooManyWords(doc.metadata.word_count, cap)
    return doc
