"""Text files in the encodings editors actually save are read correctly, or refused.

Before, every .txt was read as UTF-8 with bad bytes replaced: a UTF-16 file (what
Windows Notepad saves as "Unicode") became NULs and replacement characters, and
was sent to the model like that.
"""

import codecs

import pytest
from fastapi.testclient import TestClient

from api import index
from app.demo import guards as g
from app.parsing.errors import UnsupportedDocument
from app.parsing.router import parse_document
from app.parsing.text_parser import decode_text

TEXT = "# Kapitel 5\nDie Photosynthese wandelt Licht in Energie um. Grüne Blätter, „Zucker“ – 5 €.\n"
LATIN = "# Kapitel 5\nGrüne Blätter speichern Stärke. Größe: 5 µm.\n"


@pytest.mark.parametrize("data,encoding", [
    (TEXT.encode("utf-8"), "utf-8"),
    (codecs.BOM_UTF8 + TEXT.encode("utf-8"), "utf-8-sig"),
    (TEXT.encode("utf-16"), "utf-16"),                       # Notepad's "Unicode"
    (codecs.BOM_UTF16_BE + TEXT.encode("utf-16-be"), "utf-16"),
    (TEXT.encode("utf-16-le"), "utf-16-le"),                 # no byte-order mark
    (TEXT.encode("utf-16-be"), "utf-16-be"),
    (TEXT.encode("utf-32"), "utf-32"),
    (TEXT.encode("cp1252"), "cp1252"),                       # Windows "ANSI"
], ids=["utf8", "utf8-bom", "utf16-bom", "utf16be-bom", "utf16le", "utf16be", "utf32", "cp1252"])
def test_common_encodings_decode_to_the_same_text(data, encoding):
    assert decode_text(data) == (TEXT, encoding)


def test_latin1_that_is_not_cp1252_still_reads():
    data = LATIN.encode("latin-1") + b"\x81"                  # 0x81 is unassigned in cp1252
    text, encoding = decode_text(data)
    assert encoding == "latin-1" and "Grüne Blätter" in text and "Größe" in text


@pytest.mark.parametrize("data", [
    bytes(range(256)) * 20,                                   # binary
    b"\x89PNG\r\n\x1a\n" + bytes(2000),                       # an image renamed .txt
    codecs.BOM_UTF16_LE + b"\x00\xd8\x41",                    # broken UTF-16
    "text with a NUL\x00 inside".encode("utf-8"),
    TEXT.encode("utf-8") + b"\xff",                          # UTF-8 with one bad byte
], ids=["binary", "png", "broken-utf16", "nul", "utf8-with-a-bad-byte"])
def test_what_is_not_text_is_refused(data):
    with pytest.raises(UnsupportedDocument, match="Save it as UTF-8"):
        decode_text(data)


def test_parsed_text_never_carries_replacement_characters(tmp_path):
    (tmp_path / "notepad.txt").write_bytes(TEXT.encode("utf-16"))
    doc = parse_document(tmp_path / "notepad.txt")
    body = " ".join(s.title + " " + s.text for s in doc.sections)
    assert "Grüne Blätter" in body and "\ufffd" not in body and "\x00" not in body
    assert doc.metadata.word_count == len(TEXT.split())


def test_the_demo_refuses_unreadable_text_with_a_clear_message(monkeypatch):
    monkeypatch.setattr(index, "guards", g.Guards())
    client = TestClient(index.app, headers={"Origin": "http://testserver"})
    r = client.post("/api/demo/read", files={"file": ("a.txt", bytes(range(256)) * 20)})
    assert (r.status_code, r.json()["error"]["code"]) == (422, "unreadable")
    assert "Save it as UTF-8" in r.json()["error"]["message"]
