"""Office files that expand far beyond their size are refused before they are opened.

Before this guard, a 966 KB DOCX holding 400 MB of XML took 381 s and 2.3 GB to be
refused, because the word cap ran after python-docx had built the whole document.
"""

import io
import time
import zipfile

import docx
import pytest
from fastapi.testclient import TestClient
from pptx import Presentation

from api import index
from app.config import settings
from app.demo import guards as g
from app.parsing.errors import TooManyWords, UnsupportedDocument
from app.parsing.office_guard import MAX_PARAGRAPHS, MAX_XML_BYTES
from app.parsing.router import parse_document

W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'


def _docx_with_body(path, body: str):
    """A real DOCX whose body is replaced by ``body`` (raw WordprocessingML)."""
    seed = io.BytesIO()
    d = docx.Document()
    d.add_paragraph("seed")
    d.save(seed)
    source = zipfile.ZipFile(seed)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as out:
        for info in source.infolist():
            data = source.read(info.filename)
            if info.filename == "word/document.xml":
                text = data.decode()
                start = text.index("<w:body>") + len("<w:body>")
                data = (text[:start] + body + text[text.index("<w:sectPr", start):]).encode()
            out.writestr(info, data)
    return path


def _refused_quickly(path, match):
    t0 = time.perf_counter()
    with pytest.raises(UnsupportedDocument, match=match) as caught:
        parse_document(path)
    assert time.perf_counter() - t0 < 5
    return caught.value


def test_a_docx_with_too_many_words_is_refused_while_streaming(tmp_path):
    body = "<w:p><w:r><w:t>word word word word word</w:t></w:r></w:p>" * 200_000
    path = _docx_with_body(tmp_path / "words.docx", body)
    assert path.stat().st_size < 200_000                      # a small upload...
    error = _refused_quickly(path, r"more than 20,000 words")  # ...holding a million words
    assert isinstance(error, TooManyWords) and error.stopped_early


def test_a_docx_that_expands_past_the_xml_limit_is_refused_unopened(tmp_path):
    padding = " " * (MAX_XML_BYTES + 1)                       # whitespace compresses ~1000:1
    path = _docx_with_body(tmp_path / "huge.docx", f"<w:p><w:r><w:t>hi</w:t></w:r></w:p>{padding}")
    assert path.stat().st_size < 1_000_000
    _refused_quickly(path, r"expands to \d+ MB of document data; the limit is 32 MB")


def test_a_docx_of_empty_paragraphs_is_refused(tmp_path):
    path = _docx_with_body(tmp_path / "empty.docx", "<w:p/>" * (MAX_PARAGRAPHS + 1))
    _refused_quickly(path, r"more than 20,000 paragraphs")


def test_a_pptx_with_too_many_words_is_refused(tmp_path):
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Title"
    frame = slide.placeholders[1].text_frame
    frame.text = "word " * 10
    for _ in range(2_100):
        frame.add_paragraph().text = "word " * 10
    prs.save(tmp_path / "deck.pptx")
    _refused_quickly(tmp_path / "deck.pptx", r"more than 20,000 words")


def test_ordinary_office_files_still_parse(tmp_path):
    d = docx.Document()
    d.add_heading("Photosynthesis", 1)
    d.add_paragraph("Plants convert light energy into chemical energy. " * 40)
    d.save(tmp_path / "chapter.docx")
    assert parse_document(tmp_path / "chapter.docx").metadata.word_count == 282   # "# Photosynthesis" + 7 x 40

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Respiration"
    slide.placeholders[1].text = "Cells release energy from glucose. " * 30
    prs.save(tmp_path / "deck.pptx")
    assert parse_document(tmp_path / "deck.pptx").metadata.word_count > 100


def test_a_file_that_is_not_a_zip_gets_a_clear_message(tmp_path):
    (tmp_path / "fake.docx").write_bytes(b"not a zip at all")
    _refused_quickly(tmp_path / "fake.docx", r"damaged or is not a Word file")


def test_the_cap_follows_the_setting(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "max_document_words", 0)      # 0 = no word cap
    body = "<w:p><w:r><w:t>" + "word " * 10 + "</w:t></w:r></w:p>"
    doc = parse_document(_docx_with_body(tmp_path / "ok.docx", body * 2_500))
    assert doc.metadata.word_count == 25_000


def test_the_demo_refuses_a_docx_bomb_fast_with_the_advertised_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(index, "guards", g.Guards())
    body = "<w:p><w:r><w:t>word word word word word</w:t></w:r></w:p>" * 200_000
    data = _docx_with_body(tmp_path / "bomb.docx", body).read_bytes()
    client = TestClient(index.app, headers={"Origin": "http://testserver"})
    t0 = time.perf_counter()
    r = client.post("/api/demo/read", files={"file": ("bomb.docx", data)})
    assert time.perf_counter() - t0 < 5
    assert (r.status_code, r.json()["error"]["code"]) == (422, "unreadable")
    message = r.json()["error"]["message"]
    assert "about 7,000 words" in message and "PPTX" not in message
