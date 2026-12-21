"""Stage 10 - Publishing.

Emits the canonical ``TeacherKnowledgePackage.json`` plus three teacher-facing
PDFs. The JSON is the contract; the PDFs are a rendering of it, generated from
the same object so they can never drift out of sync.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from app.config import settings
from app.orchestrator.events import ProgressBus
from app.orchestrator.failures import describe_failure
from app.orchestrator.state import PipelineState
from app.publishing.pdf_render import render_all
from app.schemas.package import TeacherKnowledgePackage

log = logging.getLogger("tkp.stage.10")

STAGE = "publishing"


def build_package(state: PipelineState) -> TeacherKnowledgePackage:
    assert state.document and state.classification and state.knowledge and state.plan
    return TeacherKnowledgePackage(
        run=state.manifest,
        document=state.document.metadata,
        classification=state.classification,
        knowledge=state.knowledge,
        teaching_plan=state.plan,
        classroom_content=state.classroom_content,
        activities=state.activities,
        assessment=state.assessment,
        gap_analysis=state.gaps,
        citations=state.citations,
        validation=state.validation,
    )


def write_package_json(package: TeacherKnowledgePackage, path: Path) -> None:
    path.write_text(
        json.dumps(package.model_dump(mode="json"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


async def run(state: PipelineState, bus: ProgressBus) -> None:
    bus.start(STAGE, "Assembling the Teacher Knowledge Package")

    package = build_package(state)
    out_dir = Path(settings.output_dir) / state.run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "TeacherKnowledgePackage.json"
    write_package_json(package, json_path)
    state.artifacts["package_json"] = str(json_path)
    state.artifacts["package"] = package
    bus.tick(0.5, "TeacherKnowledgePackage.json written")

    try:
        pdfs = render_all(package, out_dir)
        state.artifacts["pdfs"] = {k: str(v) for k, v in pdfs.items()}
        bus.tick(0.95, f"{len(pdfs)} PDFs rendered")
    except Exception as exc:  # noqa: BLE001 - PDFs are a convenience, not the contract
        log.exception("PDF rendering failed")
        state.artifacts["pdfs"] = {}
        bus.log(f"PDF rendering failed ({describe_failure(exc)}); "
                "JSON package is still valid")

    # No paths in events: they reach HTTP clients. The CLI prints its own.
    bus.end(STAGE, f"Package written, {len(state.artifacts['pdfs'])} PDFs")
