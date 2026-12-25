"""Vercel entrypoint for the hosted demo. The pipeline itself lives in ``app/``.

    GET  /api/health      what this deployment can do right now
    POST /api/demo/read   upload a chapter; parse it without any model call
    POST /api/demo/step   run the next step of a run

One function on purpose: every endpoint then shares the same warm instance, and
with it the in-memory limits and the response cache that makes a retry cheap.
"""

from __future__ import annotations

import logging
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# Only /tmp is writable on Vercel, and these are read when app.config is imported.
_TMP = Path(tempfile.gettempdir())
os.environ.setdefault("TKP_CACHE_DIR", str(_TMP / "tkp-cache"))
os.environ.setdefault("TKP_OUTPUT_DIR", str(_TMP / "tkp-outputs"))
os.environ.setdefault("EMBEDDING_BACKEND", "local")

from fastapi import FastAPI, File, Request, UploadFile  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from app.config import settings  # noqa: E402
from app.demo import guards as g  # noqa: E402
from app.demo import ledger  # noqa: E402
from app.demo import steps  # noqa: E402
from app.demo.token import InvalidToken, seal, unseal_with_age  # noqa: E402
from app.limits import MB  # noqa: E402
from app.orchestrator.graph import PipelineAborted  # noqa: E402
from app.parsing.errors import TooManyWords, UnsupportedDocument  # noqa: E402

log = logging.getLogger("tkp.demo.api")
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)

FORMATS = [".pdf", ".docx", ".txt", ".md"]
# Vercel refuses request bodies over 4.5 MB, so the app's own 10 MB cap cannot apply.
MAX_UPLOAD_MB = min(settings.max_upload_mb, 4)
NOT_CONFIGURED = "Live runs are switched off on this deployment: no model key is set."

app = FastAPI(title="Teacher AI Platform demo", docs_url=None, redoc_url=None, openapi_url=None)
guards = g.Guards()
# Shared record of finished steps, when Upstash is configured (see app.demo.ledger).
store: ledger.Store | None = ledger.from_env()


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, *, retry: bool = False,
                 retry_after: int | None = None, token: str | None = None) -> None:
        self.status, self.retry_after = status, retry_after
        self.body: dict[str, Any] = {"code": code, "message": message, "retry": retry}
        if token:
            self.body["token"] = token


@app.exception_handler(ApiError)
async def _api_error(_: Request, exc: ApiError) -> JSONResponse:
    headers = {"Retry-After": str(exc.retry_after)} if exc.retry_after else {}
    return JSONResponse({"error": exc.body}, exc.status, headers)


@app.exception_handler(g.LimitHit)
async def _limit_hit(_: Request, exc: g.LimitHit) -> JSONResponse:
    return JSONResponse({"error": {"code": exc.code, "message": str(exc),
                                   "retry": exc.code == "rate_limited"}},
                        429, {"Retry-After": str(exc.retry_after)})


def _same_origin(request: Request) -> bool:
    site = request.headers.get("sec-fetch-site")     # set by the browser, not by the page
    if site:
        return site == "same-origin"
    origin = request.headers.get("origin", "")
    host = request.headers.get("x-forwarded-host") or request.headers.get("host", "")
    return bool(origin) and urlsplit(origin).netloc == host


@app.middleware("http")
async def same_origin_only(request: Request, call_next):
    """Refuse other sites' pages. A script can forge headers; the limits cover that."""
    if request.method == "POST" and not _same_origin(request):
        return JSONResponse({"error": {"code": "cross_origin", "retry": False,
                                       "message": "This API only serves its own page."}}, 403)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    return response


def _mode() -> str:
    """live: a real model. mock: placeholder text, only when asked for. off: no key."""
    if settings.offline:
        return "mock"
    return "live" if settings.has_api_key else "off"


def _too_long(words: str) -> str:
    """One wording, with one figure, for every chapter the demo refuses for length."""
    limit = steps.words_within(g.MAX_REQUESTS_PER_RUN)
    return (f"This chapter has {words} words. The hosted demo takes chapters of up to "
            f"about {limit:,} words, so that a run fits in its {g.MAX_REQUESTS_PER_RUN} "
            "model requests. Try a shorter chapter.")


def _need_provider() -> None:
    if _mode() == "off":
        raise ApiError(503, "not_configured", NOT_CONFIGURED)


def _ip(request: Request) -> str:
    """The visitor's address, for the rate limits.

    Vercel sets x-vercel-forwarded-for to the client's public IP, and unlike
    X-Forwarded-For a proxy placed in front of Vercel cannot overwrite it.
    X-Forwarded-For is not read at all: wherever Vercel is not the one writing
    it, any client can. Off Vercel (a local run) the socket's peer is used.
    """
    vercel = request.headers.get("x-vercel-forwarded-for", "").split(",")[0].strip()
    return vercel or (request.client.host if request.client else "unknown")


@app.api_route("/api/health", methods=["GET", "HEAD"])
async def health() -> dict[str, Any]:
    mode, unavailable = _mode(), None
    if mode == "off":
        unavailable = NOT_CONFIGURED
    elif mode == "live":
        try:
            guards.check_available()
        except g.LimitHit as exc:
            unavailable = str(exc)
    return {
        "status": "ok",
        "mode": mode,
        "model": {"live": settings.model, "mock": "mock:deterministic", "off": None}[mode],
        "unavailable": unavailable,
        "limits": {
            "upload_mb": MAX_UPLOAD_MB, "words": steps.words_within(g.MAX_REQUESTS_PER_RUN),
            "formats": FORMATS, "periods": steps.MAX_PERIODS, "runs_per_day": g.DAILY_RUNS,
        },
        "topical_grounding_threshold": settings.topical_grounding_threshold,
        # Whether a replayed step is stopped across instances, or per instance only.
        "replay_protection": "shared" if store is not None else "per-instance",
    }


@app.post("/api/demo/read")
async def read(request: Request, file: UploadFile = File(...)) -> dict[str, Any]:
    _need_provider()
    guards.check_rate("read", _ip(request), g.UPLOADS_PER_HOUR)
    original = Path((file.filename or "").replace("\\", "/")).name
    suffix = Path(original).suffix.lower()
    if suffix not in FORMATS:
        raise ApiError(415, "unsupported_type", "Upload a PDF, DOCX, TXT or MD file.")
    data = await file.read(MAX_UPLOAD_MB * MB + 1)
    if len(data) > MAX_UPLOAD_MB * MB:
        raise ApiError(413, "too_large",
                       f"The hosted demo accepts files up to {MAX_UPLOAD_MB} MB.")
    if not data:
        raise ApiError(422, "empty", "This file is empty.")

    # Keep the visitor's filename: the parsers record it in the package.
    stem = re.sub(r"[^\w .()-]+", "_", Path(original).stem).strip(" .")[:80] or "chapter"
    # ignore_cleanup_errors: on Windows a damaged PDF can still be locked here.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        path = Path(tmp) / f"{stem}{suffix}"
        path.write_bytes(data)
        try:
            run = await steps.read_document(path)
        except PipelineAborted as exc:
            cause = exc.__cause__
            log.warning("could not read a %s upload: %s", suffix, type(cause).__name__)
            if isinstance(cause, TooManyWords):
                message = _too_long(f"more than {cause.cap:,}" if cause.stopped_early
                                    else f"{cause.words:,}")
            elif isinstance(cause, UnsupportedDocument):
                message = str(cause)
            else:
                message = "This file could not be read. It may be damaged or password-protected."
            raise ApiError(422, "unreadable", message) from exc

    doc = run.state.document
    assert doc is not None
    needed = steps.estimate_requests(run.state)
    if _mode() == "live" and needed > g.MAX_REQUESTS_PER_RUN:
        raise ApiError(422, "over_budget", _too_long(f"{doc.metadata.word_count:,}"))
    try:
        token = seal(run.dump())
    except InvalidToken as exc:
        raise ApiError(413, "too_large", str(exc)) from exc
    return {
        "token": token,
        "steps": steps.remaining_steps(run),
        "document": {"filename": original[:120], "words": doc.metadata.word_count,
                     "sections": len(doc.sections), "tables": len(doc.tables)},
        "requests": needed,
    }


class StepRequest(BaseModel):
    token: str


_STOPPED = {
    "daily_quota": (429, "quota_exhausted",
                    "Today's free model quota ran out during this step. It resets at midnight "
                    "Pacific time. Keep this tab open to continue from here after that."),
    "rate_limit": (429, "busy",
                   "The model is limiting requests per minute. Wait a minute, then retry."),
    "time_budget": (504, "too_slow",
                    "The model was too slow, so this step was stopped before the host's time "
                    "limit. The steps before it are kept."),
    "failed": (502, "step_failed",
               "The model refused the request or returned something unusable. The steps "
               "before this one are kept."),
}


_PAUSED = {
    "quota_exhausted": "Today's free model quota is used up, so this run is paused before "
                       "its next step. The quota resets at midnight Pacific time. Keep this "
                       "tab open and retry then: the steps before this one are kept.",
    "daily_cap": "The demo has already used today's live run, so this run is paused before "
                 "its next step. It resets at midnight Pacific time. Keep this tab open "
                 "and retry then: the steps before this one are kept.",
}


STEP_RUNNING = ("This step is already running for this run, perhaps in another tab. "
                "Wait a few seconds, then retry.")
STEP_DONE = ("This step has already run. Continue in the tab that ran it, or upload "
             "the chapter again for a new run.")
STORE_DOWN = ("The demo cannot check this run's progress right now, so it will not risk "
              "running a step twice. Retry in a minute.")


@app.post("/api/demo/step")
async def step(request: Request, body: StepRequest) -> dict[str, Any]:
    _need_provider()
    guards.check_rate("step", _ip(request), g.STEPS_PER_HOUR)
    try:
        data, age = unseal_with_age(body.token)
        run = steps.DemoRun.load(data)
    except InvalidToken as exc:
        raise ApiError(400, "invalid_run", str(exc)) from exc
    current = run.step
    claim = None
    if _mode() == "live":
        claim = await ledger.begin(store, run.state.run_id, current, token_age=age)
        if claim.outcome == "done":
            if claim.response is not None:
                log.info("step %s of run %s replayed from the store", current,
                         run.state.run_id)
                return claim.response
            raise ApiError(409, "step_done", STEP_DONE)
        if claim.outcome == "running":
            raise ApiError(409, "step_running", STEP_RUNNING, retry=True, retry_after=15)
        if claim.outcome == "unavailable":
            raise ApiError(503, "store_unavailable", STORE_DOWN, retry=True, retry_after=60)
        try:
            guards.start_step(run.state.run_id, current)
        except g.LimitHit as exc:
            await ledger.abandon(store, claim)
            if current == "understand" or exc.code not in _PAUSED:
                raise
            # Mid-run: nothing ran, so the browser keeps its token and can go on later.
            raise ApiError(429, exc.code, _PAUSED[exc.code], retry=True,
                           retry_after=exc.retry_after) from exc

    try:
        result = await steps.run_step(run)
    except steps.StepStopped as exc:
        await ledger.abandon(store, claim)
        log.warning("step %s stopped: %s", current, exc.reason)
        if exc.reason == "daily_quota":
            guards.mark_exhausted()
        status, code, message = _STOPPED[exc.reason]
        wait = {"daily_quota": g.seconds_to_reset(), "rate_limit": 60}.get(exc.reason)
        raise ApiError(status, code, message, retry=True, retry_after=wait,
                       token=seal(exc.run.dump())) from exc
    except BaseException:
        await ledger.abandon(store, claim)
        raise

    if result is not None:
        response = {"done": True, **result}
    else:
        response = {"done": False, "token": seal(run.dump()),
                    "steps": steps.remaining_steps(run)}
    if claim is not None:
        await ledger.finish(store, claim, response)
    return response
