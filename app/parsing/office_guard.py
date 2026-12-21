"""Bound the work an Office file can cause before python-docx or python-pptx opens it.

DOCX and PPTX files are zip archives of XML. A 1 MB upload can expand to hundreds
of megabytes of XML, and the python-docx/python-pptx object models are slow on
it: one such file took 381 s and 2.3 GB here before the word cap, which ran
after parsing, refused it. So the archive is checked first, then the text is
counted while the XML streams, and the file is refused as soon as a limit is
crossed.

The declared sizes are a safe bound: zipfile never returns more bytes than an
entry declares, and fails the CRC check if the data was longer.
"""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

from lxml import etree

from app.config import settings
from app.limits import MB
from app.parsing.errors import TooManyWords, UnsupportedDocument

MAX_PARTS = 2_000                # files inside the archive
MAX_XML_BYTES = 32 * MB          # all XML parts together, uncompressed
MAX_PARAGRAPHS = 20_000          # a 20,000-word chapter has a few thousand

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p"
_A = "{http://schemas.openxmlformats.org/drawingml/2006/main}p"
_TEXT_PARTS = {
    ".docx": (re.compile(r"word/document\.xml"), _W),
    ".pptx": (re.compile(r"ppt/slides/slide\d+\.xml"), _A),
}
_KIND = {".docx": "Word", ".pptx": "PowerPoint"}


def check_office_file(path: Path) -> None:
    """Raise UnsupportedDocument if the file would be too costly to open."""
    suffix = path.suffix.lower()
    kind = _KIND[suffix]
    try:
        archive = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError) as exc:
        raise UnsupportedDocument(f"This file is damaged or is not a {kind} file.") from exc

    with archive:
        parts = archive.infolist()
        if len(parts) > MAX_PARTS:
            raise UnsupportedDocument(
                f"This {kind} file has {len(parts):,} internal parts; the limit is "
                f"{MAX_PARTS:,}. Please upload a single chapter.")
        xml = sum(p.file_size for p in parts if p.filename.endswith((".xml", ".rels")))
        if xml > MAX_XML_BYTES:
            raise UnsupportedDocument(
                f"This {kind} file expands to {xml / MB:,.0f} MB of document data; the "
                f"limit is {MAX_XML_BYTES // MB} MB. Please upload a single chapter.")

        pattern, tag = _TEXT_PARTS[suffix]
        cap = settings.max_document_words
        words = paragraphs = 0
        try:
            for part in parts:
                if not pattern.fullmatch(part.filename):
                    continue
                with archive.open(part) as stream:
                    for _, element in etree.iterparse(
                        stream, events=("end",), tag=tag,
                        resolve_entities=False, no_network=True,
                    ):
                        paragraphs += 1
                        words += len("".join(element.itertext()).split())
                        if cap and words > cap:
                            raise TooManyWords(words, cap, stopped_early=True)
                        if paragraphs > MAX_PARAGRAPHS:
                            raise UnsupportedDocument(
                                f"This {kind} file has more than {MAX_PARAGRAPHS:,} "
                                "paragraphs. Please upload a single chapter.")
                        # Keep memory flat: drop what has been counted.
                        element.clear()
                        while element.getprevious() is not None:
                            del element.getparent()[0]
        except (etree.XMLSyntaxError, zipfile.BadZipFile) as exc:
            raise UnsupportedDocument(f"This file is damaged or is not a {kind} file.") from exc
