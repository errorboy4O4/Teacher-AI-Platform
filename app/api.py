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

Access. Each run spends the model key, so the gateway is local by default: with
no TKP_GATEWAY_TOKEN set it answers only this machine (loopback). With a token
set it answers anyone who sends ``Authorization: Bearer <token>``. Health is
always open, for load balancers. Browsers from other sites are refused by CORS
unless TKP_CORS_ORIGINS lists them.
"""

from __future__ import annotations

import hmac
import logging
import os
import shutil
import uuid
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.config import settings
from app.limits import MB, UploadTooLarge, check_upload_size
from app.orchestrator.events import ProgressBus
from app.orchestrator.failures import describe_failure
from app.orchestrator.graph import PipelineAborted, get_runner, run_pipeline
from app.orchestrator.state import TeachingPreferences
from app.parsing.router import SUPPORTED
from app.schemas.document import ContentProfile

log = logging.getLogger("tkp.api")
logging.basicConfig(level=getattr(logging, settings.log_level, logging.INFO),
                    format="%(asctime)s %(levelname)-7s %(name)s | %(message)s")

app = FastAPI(
    title="Teacher AI Platform",
    version="0.1.0",
    description="Converts an educational document into a Teacher Knowledge Package.",
)

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

# Single-process registry. A multi-worker deployment would move this to Redis;
# the interface (get/set by run_id) is intentionally trivial to swap.
RUNS: dict[str, dict[str, Any]] = {}
MAX_RUNS = int(os.getenv("TKP_MAX_RUNS", "50"))      # finished runs beyond it are forgotten

_LOOPBACK = {"127.0.0.1", "::1", "localhost"}
_OPEN_PATHS = {"/api/health"}


def _cors_origins() -> list[str]:
    return [o.strip() for o in os.getenv("TKP_CORS_ORIGINS", "").split(",") if o.strip()]


@app.middleware("http")
async def require_access(request: Request, call_next):
    if request.method == "OPTIONS" or request.url.path in _OPEN_PATHS:
        return await call_next(request)
    token = os.getenv("TKP_GATEWAY_TOKEN", "")
    if token:
        sent = request.headers.get("authorization", "")
        if not hmac.compare_digest(sent.encode(), f"Bearer {token}".encode()):
            return JSONResponse({"detail": "Send Authorization: Bearer <TKP_GATEWAY_TOKEN>."},
                                401, {"WWW-Authenticate": "Bearer"})
    elif (request.client.host if request.client else "") not in _LOOPBACK:
        return JSONResponse({"detail": "This gateway answers only this machine. Set "
                                       "TKP_GATEWAY_TOKEN to serve other machines."}, 403)
    return await call_next(request)


# Added last, so it wraps the access check and refusals still carry CORS headers.
app.add_middleware(
    CORSMiddleware, allow_origins=_cors_origins(),
    allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_methods=["GET", "POST"], allow_headers=["Authorization", "Content-Type"],
)


class StartRequest(BaseModel):
    declared_profile: ContentProfile | Literal["not_sure"] = "unknown"
    grade_override: Optional[str] = Field(None, max_length=40)
    period_length_minutes: Optional[int] = Field(None, ge=10, le=180)
    max_periods: Optional[int] = Field(None, ge=1, le=20)
    teaching_style: Optional[str] = Field(None, max_length=80)
    class_size: Optional[int] = Field(None, ge=1, le=500)
    resource_level: Literal["low", "standard", "well_equipped"] = "standard"
    language: str = Field("en", min_length=2, max_length=20)
    curriculum_board: str = Field("generic", max_length=60)
    focus_note: Optional[str] = Field(None, max_length=1000)

    def to_prefs(self) -> TeachingPreferences:
        data = self.model_dump()
        data.pop("declared_profile")
        return TeachingPreferences(**data)


def _remove(path: str) -> None:
    """Best effort: on Windows a damaged PDF can stay locked by the PDF library."""
    try:
        Path(path).unlink(missing_ok=True)
    except OSError as exc:
        log.warning("could not remove %s: %s", path, exc)


def _forget(run_id: str) -> None:
    """Drop a run and the files it left: its upload and its output folder."""
    entry = RUNS.pop(run_id)
    if not entry["bus"].closed:
        entry["bus"].done("Upload expired. Please upload the chapter again.")
    _remove(entry["path"])
    state = entry.get("state")
    if state is not None and state.artifacts.get("package_json"):
        shutil.rmtree(Path(state.artifacts["package_json"]).parent, ignore_errors=True)


def _make_room() -> None:
    """Forget the oldest runs that are not running, so memory and disk stay bounded."""
    for run_id in [r for r, e in RUNS.items() if e["status"] != "running"]:
        if len(RUNS) < MAX_RUNS:
            return
        _forget(run_id)
    if len(RUNS) >= MAX_RUNS:
        raise HTTPException(503, f"{MAX_RUNS} runs are in progress. Try again later.")


@app.api_route("/api/health", methods=["GET", "HEAD"])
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
        # Keep admission and insertion on the same event-loop turn.
        _make_room()
    except UploadTooLarge:
        _remove(str(dest))
        raise HTTPException(413, f"File too large: the limit is {settings.max_upload_mb} MB. "
                                 "Please upload a single chapter.") from None
    except BaseException:
        # Also handle cancellation while awaiting file.read().
        _remove(str(dest))
        raise
    name = Path((file.filename or "").replace("\\", "/")).name[:120] or dest.name
    RUNS[run_id] = {
        "status": "uploaded", "path": str(dest),
        "filename": name, "bus": ProgressBus(run_id),
    }
    log.info("uploaded %s -> run %s", name, run_id)
    return {"run_id": run_id, "filename": name}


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
        # PipelineAborted is written from describe_failure already, and says which stage.
        entry["error"] = str(exc) if isinstance(exc, PipelineAborted) else describe_failure(exc)
        if not bus.closed:
            bus.done(f"Run failed: {entry['error']}")
    finally:
        _remove(entry["path"])                           # parsed; no longer needed


@app.post("/api/runs/{run_id}/start")
async def start(run_id: str, req: StartRequest, background: BackgroundTasks) -> dict[str, str]:
    entry = RUNS.get(run_id)
    if not entry:
        raise HTTPException(404, "unknown run_id")
    if entry["status"] != "uploaded":
        # The upload is deleted once read, and a second run would spend the key again.
        raise HTTPException(409, f"run is already {entry['status']}; upload the file "
                                 "again to start a new run")
    entry["status"] = "running"
    background.add_task(_execute, run_id, req)
    return {"run_id": run_id, "status": "running"}


@app.get("/api/runs/{run_id}/events")
async def events(run_id: str) -> StreamingResponse:
    """SSE stream: `data: {"stage": "...", "progress": 60}` frames.

    Every subscriber gets the run from its first event, however late it joins,
    and the stream ends once the run has.
    """
    entry = RUNS.get(run_id)
    if not entry:
        raise HTTPException(404, "unknown run_id")
    bus: ProgressBus = entry["bus"]

    async def gen():
        async for ev in bus.stream():
            yield f"data: {ev.to_json()}\n\n"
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
