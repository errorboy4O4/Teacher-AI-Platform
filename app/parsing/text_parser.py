from __future__ import annotations

import codecs
import logging
from pathlib import Path

from app.parsing.common import build_sections, equation_density
from app.parsing.errors import UnsupportedDocument
from app.schemas.document import DocumentMetadata, ParsedDocument

log = logging.getLogger("tkp.parse.text")

# UTF-32 first: its little-endian mark starts with UTF-16's.
_BOMS = [
    (codecs.BOM_UTF32_LE, "utf-32"), (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF8, "utf-8-sig"),
    (codecs.BOM_UTF16_LE, "utf-16"), (codecs.BOM_UTF16_BE, "utf-16"),
]
_UNREADABLE = ("This text file is not in an encoding that can be read. Save it as UTF-8 "
               "and upload it again.")


def _utf16_without_bom(raw: bytes) -> str | None:
    """UTF-16 text in a Latin script has a NUL in every other byte."""
    if len(raw) < 4 or len(raw) % 2:
        return None
    even, odd = raw[0::2].count(0), raw[1::2].count(0)
    half = len(raw) // 2
    if odd > half * 0.3 and even < half * 0.05:
        return "utf-16-le"
    if even > half * 0.3 and odd < half * 0.05:
        return "utf-16-be"
    return None


def _has_utf8_sequences(raw: bytes) -> bool:
    """True if the bytes hold valid multi-byte UTF-8, which Latin-1 text almost never does."""
    return any(ord(ch) > 127 and ch != "\ufffd" for ch in raw.decode("utf-8", "replace"))


def _looks_like_text(text: str) -> bool:
    if "\x00" in text or "\ufffd" in text:
        return False
    control = sum(1 for ch in text if ord(ch) < 32 and ch not in "\t\n\r\f")
    return control <= len(text) * 0.01


def decode_text(raw: bytes) -> tuple[str, str]:
    """Return (text, encoding), or raise UnsupportedDocument.

    Byte-order marks are trusted, then UTF-16 without one, then UTF-8, then
    Windows-1252 and Latin-1, which accept any byte: so the result is checked
    for what binary data leaves behind before it is accepted. A file that
    decodes to replacement characters or NULs never reaches the model.
    """
    encodings = [enc for bom, enc in _BOMS if raw.startswith(bom)][:1]
    if not encodings:
        utf16 = _utf16_without_bom(raw)
        encodings = [utf16] if utf16 else ["utf-8", "cp1252", "latin-1"]
    for encoding in encodings:
        try:
            text = raw.decode(encoding)
        except UnicodeDecodeError:
            if encoding == "utf-8" and _has_utf8_sequences(raw):
                break   # mostly UTF-8 with a bad byte: cp1252 would turn "ü" into "Ã¼"
            continue
        if _looks_like_text(text):
            return text, encoding
        break           # decoded, but not text: a later, looser guess would only hide it
    raise UnsupportedDocument(_UNREADABLE)


def parse_text(path: Path, doc_id: str) -> ParsedDocument:
    raw, encoding = decode_text(path.read_bytes())
    if encoding not in ("utf-8", "utf-8-sig"):
        log.info("%s read as %s", path.name, encoding)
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
