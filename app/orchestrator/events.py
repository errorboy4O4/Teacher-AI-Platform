"""Progress event bus backing the streaming API.

Kept transport-agnostic on purpose: the pipeline pushes ``ProgressEvent``s into
an asyncio.Queue, and the FastAPI layer drains that queue into SSE frames. The
same bus is consumed synchronously by the CLI without any knowledge of
HTTP.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Optional

EventKind = Literal["stage_start", "stage_end", "progress", "log", "error", "done"]

# Declared weights so the overall 0-100 progress bar is monotonic and honest:
# generation stages genuinely take longer, so they own more of the bar.
STAGE_WEIGHTS: dict[str, int] = {
    "document_intelligence": 6,
    "indexing": 4,
    "classification": 6,
    "knowledge_extraction": 14,
    "teaching_planner": 10,
    "content_generation": 24,
    "activity_generation": 10,
    "assessment_generation": 12,
    "gap_analysis": 6,
    "validation": 5,
    "publishing": 3,
}
STAGE_ORDER: list[str] = list(STAGE_WEIGHTS)


@dataclass
class ProgressEvent:
    stage: str
    progress: int
    kind: EventKind = "progress"
    message: str = ""
    detail: dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, default=str)


class ProgressBus:
    """Progress of one run. Each subscriber gets the whole history, then live events.

    One shared queue, as before, gave each event to a single reader: a second
    reader split the events with the first, and one arriving after the run had
    ended waited forever for a closing event the first had already taken.
    """

    def __init__(self, run_id: str) -> None:
        self.run_id = run_id
        self.history: list[ProgressEvent] = []
        self.closed = False
        self._subscribers: list[asyncio.Queue[Optional[ProgressEvent]]] = []
        self._completed_weight = 0
        self._current: str | None = None

    # -- producer side --------------------------------------------------
    def _emit(self, ev: ProgressEvent) -> None:
        self.history.append(ev)
        for queue in self._subscribers:
            queue.put_nowait(ev)

    def _base(self, stage: str) -> int:
        return sum(STAGE_WEIGHTS[s] for s in STAGE_ORDER[: STAGE_ORDER.index(stage)]) \
            if stage in STAGE_WEIGHTS else self._completed_weight

    def start(self, stage: str, message: str = "") -> None:
        self._current = stage
        self._emit(ProgressEvent(stage=stage, progress=self._base(stage),
                                 kind="stage_start", message=message or f"{stage} started"))

    def tick(self, fraction: float, message: str = "", **detail: Any) -> None:
        """Report intra-stage progress; ``fraction`` in [0,1]."""
        stage = self._current or "pipeline"
        span = STAGE_WEIGHTS.get(stage, 0)
        pct = self._base(stage) + int(span * max(0.0, min(1.0, fraction)))
        self._emit(ProgressEvent(stage=stage, progress=pct, message=message, detail=detail))

    def end(self, stage: str, message: str = "", **detail: Any) -> None:
        self._completed_weight = self._base(stage) + STAGE_WEIGHTS.get(stage, 0)
        self._emit(ProgressEvent(stage=stage, progress=self._completed_weight,
                                 kind="stage_end", message=message or f"{stage} complete",
                                 detail=detail))

    def log(self, message: str, **detail: Any) -> None:
        self._emit(ProgressEvent(stage=self._current or "pipeline",
                                 progress=self._completed_weight, kind="log",
                                 message=message, detail=detail))

    def error(self, stage: str, message: str) -> None:
        self._emit(ProgressEvent(stage=stage, progress=self._completed_weight,
                                 kind="error", message=message))

    def done(self, message: str = "Teacher Knowledge Package ready", **detail: Any) -> None:
        self._emit(ProgressEvent(stage="done", progress=100, kind="done",
                                 message=message, detail=detail))
        self.closed = True
        for queue in self._subscribers:
            queue.put_nowait(None)       # sentinel closes each stream

    # -- consumer side --------------------------------------------------
    async def stream(self):
        """Every event so far, then each new one, ending when the run is done."""
        queue: asyncio.Queue[Optional[ProgressEvent]] = asyncio.Queue()
        for ev in self.history:
            queue.put_nowait(ev)
        if self.closed:
            queue.put_nowait(None)
        self._subscribers.append(queue)
        try:
            while (ev := await queue.get()) is not None:
                yield ev
        finally:
            self._subscribers.remove(queue)
