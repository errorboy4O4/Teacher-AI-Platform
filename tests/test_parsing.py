"""Stage 1: structure preservation and cost-aware routing."""

from pathlib import Path

from app.parsing import parse_document
from app.parsing.common import classify_heading, equation_density
from app.parsing.router import UnsupportedDocument
import pytest


def test_numbered_and_markdown_headings_detected():
    assert classify_heading("6.2 Nutrition") == (True, 2)
    assert classify_heading("## Light Reaction") == (True, 2)
    assert classify_heading("INTRODUCTION") == (True, 1)
    assert classify_heading("Photosynthesis occurs in the chloroplast.") == (False, 0)
    # A long line is prose, not a heading, even if it looks title-ish.
    assert classify_heading("A " * 80)[0] is False


def test_equation_density_separates_stem_from_prose():
    stem = "E = mc^2\nF = ma\nv = u + at"
    prose = "The revolt began in 1857.\nIt spread across northern India."
    assert equation_density(stem) > 0.9
    assert equation_density(prose) == 0.0


def test_sections_carry_stable_ids_and_text(stem_doc):
    doc = parse_document(stem_doc)
    assert len(doc.sections) >= 4
    ids = [s.section_id for s in doc.sections]
    assert ids == sorted(ids) and len(set(ids)) == len(ids)
    assert any("Nutrition" in s.title for s in doc.sections)
    assert doc.metadata.word_count > 100
    assert doc.metadata.detected_profile == "mostly_text"


def test_unsupported_extension_rejected(tmp_path):
    bad = tmp_path / "notes.xyz"
    bad.write_text("hello")
    with pytest.raises(UnsupportedDocument):
        parse_document(bad)


NCERT_PDF = Path(__file__).parent / "fixtures" / "ncert_style_chapter.pdf"


def test_pdf_ncert_structure_survives_both_tiers():
    """A realistic NCERT-style PDF (numbered sections, keyword headings, a
    table) must keep its structure through both parsing tiers."""
    from app.parsing.pdf_parser import parse_pdf

    for tier in ("fast", "layout"):
        doc = parse_pdf(NCERT_PDF, "test", tier=tier)
        titles = [s.title for s in doc.sections]
        assert any("11.1" in t and "Force" in t for t in titles), f"{tier}: {titles}"
        assert any("11.2.1" in t for t in titles), f"{tier}: {titles}"
        assert any("WHAT YOU HAVE LEARNT" in t.upper() for t in titles), f"{tier}: {titles}"
        assert any("Exercises" in t for t in titles), f"{tier}: {titles}"
        ids = [s.section_id for s in doc.sections]
        assert ids == sorted(ids) and len(set(ids)) == len(ids)

    layout = parse_pdf(NCERT_PDF, "test", tier="layout")
    assert len(layout.tables) >= 1
    assert layout.tables[0].rows[0][0] == "Force"