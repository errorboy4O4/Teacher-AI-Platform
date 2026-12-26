"""The PDFs a teacher prints: no markup on the page, nothing cut off or overlapping."""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf
import pytest

from app.publishing.pdf_render import render_all
from app.schemas.package import TeacherKnowledgePackage

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = sorted((ROOT / "samples").glob("*.json"))
TAG = re.compile(r"</?\s*(?:b|i|br|font)\b[^>]*>|&(?:nbsp|amp|lt|gt);")


def _load(source: Path) -> TeacherKnowledgePackage:
    return TeacherKnowledgePackage.model_validate_json(source.read_text(encoding="utf-8"))


def _text(path: Path) -> str:
    with pymupdf.open(path) as doc:
        return " ".join(" ".join(page.get_text() for page in doc).split())


def _timetable(path: Path) -> list[list[tuple[pymupdf.Rect, str]]]:
    """Rows of (cell box, text inside it) for the table on the first page."""
    with pymupdf.open(path) as doc:
        page = doc[0]
        table = page.find_tables().tables[0]
        return [[(pymupdf.Rect(c), " ".join(page.get_textbox(pymupdf.Rect(c)).split()))
                 for c in row.cells] for row in table.rows]


@pytest.fixture(params=SAMPLES, ids=lambda p: p.stem)
def sample(request, tmp_path):
    pkg = _load(request.param)
    return pkg, render_all(pkg, tmp_path)


def test_no_markup_is_printed(sample):
    _, files = sample
    assert {k: TAG.findall(_text(p)) for k, p in files.items()} == dict.fromkeys(files, [])


def test_checkpoint_questions_are_printed_in_full(sample):
    pkg, files = sample
    text = _text(files["teacher_guide"])
    for content in pkg.classroom_content:
        for q in content.checkpoint_questions:
            assert " ".join(q.question.split()) in text
            assert "Expected: " + " ".join(q.expected_answer.split()) in text


def test_timetable_text_stays_inside_its_cells(sample):
    pkg, files = sample
    rows = _timetable(files["lesson_plan"])
    assert [text for _, text in rows[0]] == ["#", "Period", "Min", "Bloom", "Concepts"]
    assert [[text for _, text in row] for row in rows[1:]] == [
        [str(p.period_number), p.title, str(p.duration_minutes), p.bloom_focus,
         ", ".join(p.concepts_covered)] for p in pkg.teaching_plan.periods]


def test_angle_brackets_in_the_content_are_text_not_markup(tmp_path):
    """Model output is data: "a < b" or a stray tag must print, not format or crash."""
    pkg = _load(SAMPLES[0])
    question, title = "Is 3 < 5 & 7 > 2? <b>Why", "Less < more & <i>equal"
    pkg.classroom_content[0].checkpoint_questions[0].question = question
    pkg.teaching_plan.periods[0].title = title
    files = render_all(pkg, tmp_path)
    assert question in _text(files["teacher_guide"])
    assert _timetable(files["lesson_plan"])[1][1][1] == title


@pytest.mark.parametrize("source", SAMPLES, ids=lambda p: p.stem)
def test_published_sample_pdfs_match_the_renderer(source, tmp_path):
    """The demo links to committed PDFs; they must be rebuilt when the renderer changes."""
    published = ROOT / "frontend" / "public" / "samples" / source.stem
    for key, path in render_all(_load(source), tmp_path).items():
        assert _text(published / f"{key}.pdf") == _text(path), key
