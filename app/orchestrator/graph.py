"""Pipeline orchestration.

The pipeline is a DAG of ten stages. Two interchangeable executors implement it:

  * **LangGraph** (``TKP_ORCHESTRATOR=langgraph``, the default when installed).
    Stages become nodes on a ``StateGraph``; the graph is compiled once and
    reused. This is what makes the multi-agent structure explicit and
    inspectable - ``compiled.get_graph().draw_mermaid()`` prints the real
    architecture diagram in the README rather than a hand-drawn one.

  * **SequentialRunner**, a ~40-line fallback with identical semantics, used
    when LangGraph is not installed.

Both share the same stage functions, the same state object and the same retry
and error-isolation policy, so behaviour does not depend on which one runs.

Fault policy
------------
Stages are split into *critical* and *degradable*. A critical stage failure
(parsing, classification, extraction, planning) aborts the run - everything
downstream would be garbage. A degradable failure (activities, assessment,
gaps) is recorded in ``state.errors``, surfaced by Stage 9 as a validation
error, and the run continues so the teacher still gets a partial package.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from pathlib import Path
from typing import Awaitable, Callable

from app.config import settings
from app.llm import get_llm
from app.llm.client import LLMUsage
from app.orchestrator.events import ProgressBus
from app.orchestrator.failures import describe_failure
from app.orchestrator.state import PipelineState, TeachingPreferences
from app.schemas.package import StageTiming
from app.stages import (
    s01_document_intelligence as s01,
    s02_classification as s02,
    s03_knowledge_extraction as s03,
    s04_teaching_planner as s04,
    s05_content_generation as s05,
    s06_activity_generation as s06,
    s07_assessment_generation as s07,
    s08_gap_analysis as s08,
    s09_validation as s09,
    s10_publishing as s10,
)

log = logging.getLogger("tkp.orchestrator")

StageFn = Callable[[PipelineState, ProgressBus], Awaitable[None]]

# (name, function, critical?)
PIPELINE: list[tuple[str, StageFn, bool]] = [
    ("document_intelligence", s01.run, True),
    ("classification", s02.run, True),
    ("knowledge_extraction", s03.run, True),
    ("teaching_planner", s04.run, True),
    ("content_generation", s05.run, True),
    ("activity_generation", s06.run, False),
    ("assessment_generation", s07.run, False),
    ("gap_analysis", s08.run, False),
    ("validation", s09.run, False),
    ("publishing", s10.run, True),
]


class PipelineAborted(RuntimeError):
    pass


async def _run_stage(
    name: str, fn: StageFn, critical: bool,
    state: PipelineState, bus: ProgressBus,
) -> None:
    """Execute one stage with timing, usage accounting and fault isolation."""
    llm = get_llm()
    before = llm.usage.snapshot()
    t0 = time.perf_counter()
    try:
        await fn(state, bus)
    except Exception as exc:  # noqa: BLE001
        elapsed = time.perf_counter() - t0
        log.exception("stage %s failed after %.1fs", name, elapsed)
        reason = describe_failure(exc)
        bus.error(name, f"{name} failed: {reason}")
        state.errors.append(f"{name}: {reason}")
        if name == "validation":
            state.validation.add("stage_failure", "error",
                                 "Validation could not finish. Review before classroom use.")
        if critical:
            raise PipelineAborted(f"critical stage {name!r} failed: {reason}") from exc
    finally:
        delta = llm.usage.delta(before)
        state.manifest.stage_timings.append(
            StageTiming(
                stage=name, seconds=round(time.perf_counter() - t0, 3),
                llm_calls=delta.calls, prompt_tokens=delta.prompt_tokens,
                completion_tokens=delta.completion_tokens, cached=delta.cached,
            )
        )


# ---------------------------------------------------------------------------
class SequentialRunner:
    """Dependency-free executor with LangGraph-equivalent semantics."""

    name = "sequential"

    async def run(self, state: PipelineState, bus: ProgressBus) -> PipelineState:
        for name, fn, critical in PIPELINE:
            await _run_stage(name, fn, critical, state, bus)
        return state

    def diagram(self) -> str:
        lines = ["graph TD", "    START([upload]) --> document_intelligence"]
        names = [n for n, _, _ in PIPELINE]
        for a, b in zip(names, names[1:]):
            lines.append(f"    {a} --> {b}")
        lines.append("    publishing --> DONE([TeacherKnowledgePackage.json])")
        return "\n".join(lines)


class LangGraphRunner:
    """StateGraph executor. Nodes mutate the shared PipelineState in place."""

    name = "langgraph"

    def __init__(self) -> None:
        from langgraph.graph import END, START, StateGraph

        # A single-key schema: the domain state is our own dataclass, which
        # keeps LangGraph as an execution engine rather than a data model.
        builder = StateGraph(dict)

        def make_node(name: str, fn: StageFn, critical: bool):
            async def node(payload: dict) -> dict:
                await _run_stage(name, fn, critical,
                                 payload["state"], payload["bus"])
                return payload
            node.__name__ = name
            return node

        for name, fn, critical in PIPELINE:
            builder.add_node(name, make_node(name, fn, critical))

        names = [n for n, _, _ in PIPELINE]
        builder.add_edge(START, names[0])
        for a, b in zip(names, names[1:]):
            builder.add_edge(a, b)
        builder.add_edge(names[-1], END)

        self.compiled = builder.compile()

    async def run(self, state: PipelineState, bus: ProgressBus) -> PipelineState:
        await self.compiled.ainvoke(
            {"state": state, "bus": bus},
            config={"recursion_limit": len(PIPELINE) + 10},
        )
        return state

    def diagram(self) -> str:
        try:
            return self.compiled.get_graph().draw_mermaid()
        except Exception:  # noqa: BLE001
            return SequentialRunner().diagram()


def get_runner():
    choice = os.getenv("TKP_ORCHESTRATOR", "auto").lower()
    if choice in {"auto", "langgraph"}:
        try:
            return LangGraphRunner()
        except ImportError:
            if choice == "langgraph":
                raise
            log.info("langgraph not installed; using the sequential runner")
    return SequentialRunner()


# ---------------------------------------------------------------------------
def start_manifest(state: PipelineState, orchestrator: str) -> None:
    state.manifest.run_id = state.run_id
    state.manifest.orchestrator = orchestrator
    state.manifest.model = ("mock:deterministic" if settings.use_mock
                            else settings.resolve_model("strong"))
    state.manifest.stubbed_features = [
        "OCR for scanned PDFs (routing exists, extraction not implemented)",
        "curriculum board alignment (config flag only)",
        "multilingual generation (prompt-level only, unevaluated)",
        "figure/equation semantic extraction (inventory + density only)",
    ]


def finish_manifest(state: PipelineState, usage: LLMUsage, seconds: float) -> None:
    state.manifest.total_seconds = round(seconds, 2)
    # Report what answered, not what was configured: a fallback may have.
    if usage.by_model:
        state.manifest.models_used = dict(usage.by_model.most_common())
        state.manifest.model = ", ".join(state.manifest.models_used)
    cost = usage.cost(settings)
    state.manifest.estimated_cost_usd = None if cost is None else round(cost, 6)


async def run_pipeline(
    source_path: str,
    *,
    prefs: TeachingPreferences | None = None,
    declared_profile: str = "unknown",
    bus: ProgressBus | None = None,
    run_id: str | None = None,
) -> PipelineState:
    """Entry point used by the API and the CLI alike."""
    state = PipelineState(
        source_path=source_path,
        declared_profile=declared_profile,
        prefs=prefs or TeachingPreferences(),
    )
    if run_id:
        state.run_id = run_id
    bus = bus or ProgressBus(state.run_id)

    llm = get_llm()
    runner = get_runner()
    start_manifest(state, runner.name)

    usage_before = llm.usage.snapshot()      # the client outlives a single run
    t0 = time.perf_counter()
    try:
        await runner.run(state, bus)
    except PipelineAborted as exc:
        state.manifest.total_seconds = round(time.perf_counter() - t0, 2)
        bus.error("pipeline", str(exc))
        bus.done(f"Pipeline aborted: {exc}")
        raise
    finally:
        finish_manifest(state, llm.usage.delta(usage_before), time.perf_counter() - t0)

    # Stage 10 writes the JSON before the run is over, so the copy on disk lacks
    # the totals and its own timing. Rewrite it now that the manifest is final.
    s10.write_package_json(state.artifacts["package"], Path(state.artifacts["package_json"]))

    bus.done(
        "Teacher Knowledge Package ready",
        run_id=state.run_id,
        topical_grounding=state.validation.topical_grounding_score,
        passed=state.validation.passed,
        seconds=state.manifest.total_seconds,
        cost_usd=state.manifest.estimated_cost_usd,
    )
    return state


def run_pipeline_sync(*args, **kwargs) -> PipelineState:
    return asyncio.run(run_pipeline(*args, **kwargs))
