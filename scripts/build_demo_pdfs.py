"""Render the PDFs of the committed samples for the demo page's download links.

    python scripts/build_demo_pdfs.py

Run it after regenerating a sample. It reads samples/*.json and makes no model call.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.publishing.pdf_render import render_all  # noqa: E402
from app.schemas.package import TeacherKnowledgePackage  # noqa: E402

for source in sorted((ROOT / "samples").glob("*.json")):
    out = ROOT / "frontend" / "public" / "samples" / source.stem
    out.mkdir(parents=True, exist_ok=True)
    package = TeacherKnowledgePackage.model_validate_json(source.read_text(encoding="utf-8"))
    for key, path in render_all(package, out).items():
        path.replace(out / f"{key}.pdf")
    print(out.relative_to(ROOT), sorted(p.name for p in out.iterdir()))
