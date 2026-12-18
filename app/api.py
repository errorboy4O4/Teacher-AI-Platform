"""FastAPI gateway.

Endpoints
---------
POST /api/upload          multipart upload -> {run_id}
POST /api/runs/{id}/start kick off the pipeline as a background task
GET  /api/runs/{id}/events  Server-Sent Events stream of progress
GET  /api/runs/{id}         run status + validation summary
GET  /api/runs/{id}/package the TeacherKnowledgePackage JSON
GET  /api/runs/{id}/files/{artifact}  download a rendered PDF

Why upload and start are separate: the browser needs the run_id to open the SSE
stream *before* work begins, otherwise the first stage's events are lost.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from app.config import settings
from app.limits import MB, UploadTooLarge, check_upload_size
from app.orchestrator.events import ProgressBus
from app.orchestrator.graph import get_runner, run_pipeline
from app.orchestrator.state import TeachingPreferences
from app.parsing.router import SUPPORTED, UnsupportedDocument

log = logging.getLogger("tkp.api")
logging.basicConfig(level=getattr(logging, settings.log_level, logging.INFO),
                    format="%(asctime)s %(levelname)-7s %(name)s | %(message)s")

app = FastAPI(
    title="Teacher AI Platform",
    version="0.1.0",
    description="Converts an educational document into a Teacher Knowledge Package.",
)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

# Single-process registry. A multi-worker deployment would move this to Redis;
# the interface (get/set by run_id) is intentionally trivial to swap.
RUNS: dict[str, dict[str, Any]] = {}


class StartRequest(BaseModel):
    declared_profile: str = "unknown"
    grade_override: Optional[str] = None
    period_length_minutes: Optional[int] = None
    max_periods: Optional[int] = None
    teaching_style: Optional[str] = None
    class_size: Optional[int] = None
    resource_level: str = "standard"
    language: str = "en"
    curriculum_board: str = "generic"
    focus_note: Optional[str] = None

    def to_prefs(self) -> TeachingPreferences:
        data = self.model_dump()
        data.pop("declared_profile")
        return TeachingPreferences(**data)


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "orchestrator": get_runner().name,
        "model": "mock:deterministic" if settings.use_mock else settings.resolve_model("strong"),
        "live_llm": not settings.use_mock,
        "supported_formats": sorted(SUPPORTED),
    }


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)) -> dict[str, str]:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED:
        raise HTTPException(415, f"Unsupported file type {suffix!r}. "
                                 f"Supported: {sorted(SUPPORTED)}")
    run_id = uuid.uuid4().hex[:12]
    dest = UPLOAD_DIR / f"{run_id}{suffix}"
    written = 0
    try:
        with dest.open("wb") as fh:
            while block := await file.read(MB):
                written += len(block)
                check_upload_size(written)
                fh.write(block)
    except UploadTooLarge:
        dest.unlink(missing_ok=True)
        raise HTTPException(413, f"File too large: the limit is {settings.max_upload_mb} MB. "
                                 "Please upload a single chapter.") from None
    RUNS[run_id] = {
        "status": "uploaded", "path": str(dest),
        "filename": file.filename, "bus": ProgressBus(run_id),
    }
    log.info("uploaded %s -> run %s", file.filename, run_id)
    return {"run_id": run_id, "filename": file.filename or dest.name}


async def _execute(run_id: str, req: StartRequest) -> None:
    entry = RUNS[run_id]
    bus: ProgressBus = entry["bus"]
    try:
        state = await run_pipeline(
            entry["path"], prefs=req.to_prefs(),
            declared_profile=req.declared_profile, bus=bus, run_id=run_id,
        )
        entry["state"] = state
        entry["status"] = "complete"
    except Exception as exc:  # noqa: BLE001
        log.exception("run %s failed", run_id)
        entry["status"] = "failed"
        entry["error"] = str(exc)
        bus.done(f"Run failed: {exc}")


@app.post("/api/runs/{run_id}/start")
async def start(run_id: str, req: StartRequest, background: BackgroundTasks) -> dict[str, str]:
    entry = RUNS.get(run_id)
    if not entry:
        raise HTTPException(404, "unknown run_id")
    if entry["status"] == "running":
        raise HTTPException(409, "run already in progress")
    entry["status"] = "running"
    background.add_task(_execute, run_id, req)
    return {"run_id": run_id, "status": "running"}


@app.get("/api/runs/{run_id}/events")
async def events(run_id: str) -> StreamingResponse:
    """SSE stream: `data: {"stage": "...", "progress": 60}` frames."""
    entry = RUNS.get(run_id)
    if not entry:
        raise HTTPException(404, "unknown run_id")
    bus: ProgressBus = entry["bus"]

    async def gen():
        # Replay history so a late subscriber sees the whole run.
        for ev in list(bus.history):
            yield f"data: {ev.to_json()}\n\n"
        try:
            async for ev in bus.stream():
                yield f"data: {ev.to_json()}\n\n"
        except asyncio.CancelledError:  # client disconnected
            return
        yield 'data: {"stage": "done", "progress": 100, "kind": "close"}\n\n'

    return StreamingResponse(
        gen(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no",
                 "Connection": "keep-alive"},
    )


@app.get("/api/runs/{run_id}")
async def status(run_id: str) -> JSONResponse:
    entry = RUNS.get(run_id)
    if not entry:
        raise HTTPException(404, "unknown run_id")
    body: dict[str, Any] = {
        "run_id": run_id, "status": entry["status"], "filename": entry.get("filename"),
        "error": entry.get("error"),
        "progress": entry["bus"].history[-1].progress if entry["bus"].history else 0,
    }
    state = entry.get("state")
    if state is not None:
        body |= {
            "validation": state.validation.model_dump(mode="json"),
            "manifest": state.manifest.model_dump(mode="json"),
            "artifacts": list(state.artifacts.get("pdfs", {})),
        }
    return JSONResponse(body)


@app.get("/api/runs/{run_id}/package")
async def package(run_id: str) -> JSONResponse:
    entry = RUNS.get(run_id)
    if not entry or "state" not in entry:
        raise HTTPException(404, "package not ready")
    pkg = entry["state"].artifacts.get("package")
    if pkg is None:
        raise HTTPException(404, "package not ready")
    return JSONResponse(pkg.model_dump(mode="json"))


@app.get("/api/runs/{run_id}/files/{artifact}")
async def download(run_id: str, artifact: str) -> FileResponse:
    entry = RUNS.get(run_id)
    if not entry or "state" not in entry:
        raise HTTPException(404, "run not complete")
    state = entry["state"]
    if artifact == "package":
        path = state.artifacts.get("package_json")
    else:
        path = state.artifacts.get("pdfs", {}).get(artifact)
    if not path or not Path(path).exists():
        raise HTTPException(404, f"artifact {artifact!r} not available")
    return FileResponse(path, filename=Path(path).name)


@app.get("/api/architecture")
async def architecture() -> dict[str, str]:
    """The live orchestration graph, as Mermaid. Used to keep the README honest."""
    return {"mermaid": get_runner().diagram(), "orchestrator": get_runner().name}
