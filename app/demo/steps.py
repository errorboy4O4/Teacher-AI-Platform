"""Run the pipeline as several short requests instead of one long one.

A full chapter took 173 s and 298 s in the two committed live runs, and Vercel's
free plan ends a request at 300 s. So the stages are grouped into steps, and each
step is one HTTP request:

    understand       stages 2-3    classification, knowledge extraction
    plan             stage 4
    teach-<n>        stage 5       PERIODS_PER_STEP periods per request
    activities       stage 6
    assess           stage 7
    publish          stages 8-10   gap analysis, validation, files

Stage 1 makes no model calls and runs with the upload. The stage functions, their
order and the fault policy are the ones ``app.orchestrator.graph`` uses; only the
executor differs, and the manifest names it.

Nothing is kept on the server between steps. The state travels through the browser
as a signed token (see ``app.demo.token``).
"""

from __future__ import annotations

import base64
import functools
import os
import shutil
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from app.config import settings
from app.llm.client import LLMClient, LLMUsage, use_llm
from app.orchestrator.events import ProgressBus
from app.orchestrator.graph import (
    PIPELINE, PipelineAborted, StageFn, _run_stage, finish_manifest, start_manifest,
)
from app.orchestrator.state import PipelineState, TeachingPreferences
from app.rag.retriever import Retriever
from app.schemas.document import ParsedDocument
from app.schemas.knowledge import Classification, KnowledgeBase
from app.schemas.package import Citation, RunManifest, StageTiming, ValidationReport
from app.schemas.teaching import (
    ActivitySet, Assessment, GapAnalysis, PeriodContent, TeachingPlan,
)
from app.stages import s03_knowledge_extraction as s03
from app.stages import s05_content_generation as s05

ORCHESTRATOR = "stage-groups"
MAX_PERIODS = 6                # bounds the number of model calls in one run
PERIODS_PER_STEP = 3
# Model calls must end by then, leaving a minute under Vercel's 300 s for the rest.
STEP_BUDGET_SECONDS = float(os.getenv("DEMO_STEP_BUDGET_SECONDS", "240"))

_STAGES = {name: (name, fn, critical) for name, fn, critical in PIPELINE}

# Pydantic models on the state, by attribute. Lists and dicts are handled apart.
_MODELS: dict[str, type] = {
    "document": ParsedDocument, "classification": Classification,
    "knowledge": KnowledgeBase, "plan": TeachingPlan, "activities": ActivitySet,
    "assessment": Assessment, "gaps": GapAnalysis, "validation": ValidationReport,
    "manifest": RunManifest,
}


class StepStopped(RuntimeError):
    """The step produced nothing usable and may be retried.

    ``reason`` is an LLMError reason ("daily_quota", "rate_limit", "time_budget")
    or "failed" when a critical stage failed for any other cause.

    ``run`` is the run as it was before the step, plus the tokens and time the
    failed attempt used, so a retry does not hide them from the manifest.
    """

    def __init__(self, reason: str, run: "DemoRun", detail: str = "") -> None:
        super().__init__(detail or reason)
        self.reason = reason
        self.run = run


@dataclass
class DemoRun:
    state: PipelineState
    step: str = "understand"                       # the step to run next
    usage: LLMUsage = field(default_factory=LLMUsage)
    seconds: float = 0.0                           # server time spent in steps so far

    def dump(self) -> dict[str, Any]:
        s = self.state
        out: dict[str, Any] = {
            "step": self.step, "seconds": self.seconds,
            "usage": asdict(self.usage) | {"by_model": dict(self.usage.by_model)},
            "run_id": s.run_id, "declared_profile": s.declared_profile,
            "prefs": asdict(s.prefs), "errors": list(s.errors),
            "classroom_content": [c.model_dump(mode="json") for c in s.classroom_content],
            "citations": {k: [c.model_dump(mode="json") for c in v]
                          for k, v in s.citations.items()},
        }
        for name in _MODELS:
            value = getattr(s, name)
            out[name] = None if value is None else value.model_dump(mode="json")
        return out

    @classmethod
    def load(cls, data: dict[str, Any]) -> "DemoRun":
        state = PipelineState(
            run_id=data["run_id"], declared_profile=data["declared_profile"],
            prefs=TeachingPreferences(**data["prefs"]), errors=list(data["errors"]),
            classroom_content=[PeriodContent.model_validate(c)
                               for c in data["classroom_content"]],
            citations={k: [Citation.model_validate(c) for c in v]
                       for k, v in data["citations"].items()},
        )
        for name, model in _MODELS.items():
            if data[name] is not None:
                setattr(state, name, model.model_validate(data[name]))
        usage = LLMUsage(**(data["usage"] | {"by_model": Counter(data["usage"]["by_model"])}))
        return cls(state=state, step=data["step"], usage=usage, seconds=data["seconds"])


# ---------------------------------------------------------------------------
def step_order(periods: int) -> list[str]:
    lessons = max(1, -(-periods // PERIODS_PER_STEP))
    return ["understand", "plan", *(f"teach-{i + 1}" for i in range(lessons)),
            "activities", "assess", "publish"]


def _order_for(state: PipelineState) -> list[str]:
    # Before the plan exists, assume the maximum; the list can shrink once it does.
    return step_order(state.plan.period_count if state.plan else MAX_PERIODS)


def _lesson_range(step: str) -> range:
    first = (int(step.removeprefix("teach-")) - 1) * PERIODS_PER_STEP + 1
    return range(first, first + PERIODS_PER_STEP)


def _stages_for(step: str) -> list[tuple[str, StageFn, bool]]:
    if step.startswith("teach-"):
        name, _, critical = _STAGES["content_generation"]
        return [(name, functools.partial(s05.run, only=set(_lesson_range(step))), critical)]
    names = {
        "understand": ["classification", "knowledge_extraction"],
        "plan": ["teaching_planner"],
        "activities": ["activity_generation"],
        "assess": ["assessment_generation"],
        "publish": ["gap_analysis", "validation", "publishing"],
    }[step]
    return [_STAGES[n] for n in names]


def remaining_steps(run: DemoRun) -> list[dict[str, Any]]:
    """The steps still to run, for the progress list in the browser."""
    order = _order_for(run.state)
    periods = run.state.plan.period_count if run.state.plan else MAX_PERIODS
    out: list[dict[str, Any]] = []
    for step in order[order.index(run.step):]:
        item: dict[str, Any] = {"id": step}
        if step.startswith("teach-"):
            lessons = _lesson_range(step)
            item["periods"] = [lessons[0], min(lessons[-1], periods)]
        out.append(item)
    return out


# classification, plan, periods, activities, 2 x assessment, gaps
_FIXED_REQUESTS = 1 + 1 + MAX_PERIODS + 1 + 2 + 1
_WORDS_PER_WINDOW = 1200       # measured on science prose, chunk overlap included


def estimate_requests(state: PipelineState) -> int:
    """Model requests a full run needs if no reply has to be repaired."""
    return _FIXED_REQUESTS + len(s03._windows(state))


def words_within(requests: int) -> int:
    """Roughly how long a chapter can be for a run to fit in this many requests."""
    words = max(0, requests - _FIXED_REQUESTS) * _WORDS_PER_WINDOW // 1000 * 1000
    cap = settings.max_document_words
    return min(words, cap) if cap else words


def _merge_timings(timings: list[StageTiming]) -> list[StageTiming]:
    """One entry per stage, even when it took several requests or a retry."""
    merged: dict[str, StageTiming] = {}
    for t in timings:
        if t.stage not in merged:
            merged[t.stage] = t.model_copy()
            continue
        m = merged[t.stage]
        m.seconds = round(m.seconds + t.seconds, 3)
        m.llm_calls += t.llm_calls
        m.prompt_tokens += t.prompt_tokens
        m.completion_tokens += t.completion_tokens
        m.cached += t.cached
    return list(merged.values())


# ---------------------------------------------------------------------------
async def read_document(path: Path) -> DemoRun:
    """Stage 1. Local parsing only: no model call, so nothing is spent."""
    state = PipelineState(source_path=str(path),
                          prefs=TeachingPreferences(max_periods=MAX_PERIODS))
    start_manifest(state, ORCHESTRATOR)
    t0 = time.perf_counter()
    with use_llm(LLMClient()):
        await _run_stage(*_STAGES["document_intelligence"], state, ProgressBus(state.run_id))
    return DemoRun(state=state, seconds=time.perf_counter() - t0)


async def run_step(run: DemoRun) -> dict[str, Any] | None:
    """Run ``run.step`` and advance the run. Returns the result after the last one.

    Raises StepStopped when quota or time ran out or a critical stage failed. Any
    other stage failure is recorded and the run goes on, exactly as in a local
    run, and validation then reports it.
    """
    before = run.dump()
    state = run.state
    assert state.document is not None
    t0 = time.perf_counter()
    # Planning uses the knowledge base alone. Extraction reads ordered chunks.
    # Fit the search index only when a step actually asks for ranked sources.
    state.retriever = (None if run.step == "plan"
                       else Retriever(state.document, defer_index=True))

    llm = LLMClient()
    llm.deadline = time.monotonic() + STEP_BUDGET_SECONDS
    bus = ProgressBus(state.run_id)
    earlier = len(state.manifest.stage_timings)
    failure = ""
    with use_llm(llm):
        for name, fn, critical in _stages_for(run.step):
            try:
                await _run_stage(name, fn, critical, state, bus)
            except PipelineAborted as exc:
                failure = str(exc)
            if failure or llm.stop_reason:
                break

    run.usage.merge(llm.usage)
    run.seconds += time.perf_counter() - t0
    if failure or llm.stop_reason:
        rewound = DemoRun.load(before)
        rewound.usage, rewound.seconds = run.usage, run.seconds
        rewound.state.manifest.stage_timings = _merge_timings(
            rewound.state.manifest.stage_timings + state.manifest.stage_timings[earlier:])
        raise StepStopped(llm.stop_reason or "failed", rewound, failure)

    state.manifest.stage_timings = _merge_timings(state.manifest.stage_timings)
    order = _order_for(state)
    position = order.index(run.step) + 1
    if position < len(order):
        run.step = order[position]
        return None
    return _collect(run)


def _collect(run: DemoRun) -> dict[str, Any]:
    """Final package and PDFs, returned inline because there is nowhere to keep them."""
    state = run.state
    finish_manifest(state, run.usage, run.seconds)
    package = state.artifacts["package"]
    package.run = state.manifest
    files = {key: base64.b64encode(Path(path).read_bytes()).decode()
             for key, path in state.artifacts.get("pdfs", {}).items()}
    shutil.rmtree(Path(state.artifacts["package_json"]).parent, ignore_errors=True)
    return {"package": package.model_dump(mode="json"), "files": files}
