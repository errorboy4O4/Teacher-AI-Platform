"""Best-effort limits for a public page running on the owner's key.

Counters live in this process. Vercel can run several instances and recycles idle
ones, so a determined visitor can get past them: they stop accidents and casual
abuse. The provider's own quota is the real ceiling.

What a replayed step token can do here: the token is the run's whole state,
signed. Without a shared store (app.demo.ledger), an earlier token is a valid run
on any instance that has not seen that run. Each such instance allows that run
ATTEMPTS_PER_STEP tries of each step, of which only the first calls the model
(the response cache answers the rest), and counts it as its one run of the day.
With the store configured, a step that has run is answered from the store on every
instance, and these counters only bound what reaches it.
"""

from __future__ import annotations

import os
import time
from collections import OrderedDict, defaultdict, deque
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

# Google resets its daily quota at midnight Pacific time.
_PACIFIC = ZoneInfo("America/Los_Angeles")

DAILY_RUNS = int(os.getenv("DEMO_DAILY_RUNS", "1"))
MAX_REQUESTS_PER_RUN = int(os.getenv("DEMO_MAX_REQUESTS_PER_RUN", "18"))
UPLOADS_PER_HOUR = int(os.getenv("DEMO_UPLOADS_PER_HOUR", "10"))
STEPS_PER_HOUR = int(os.getenv("DEMO_STEPS_PER_HOUR", "40"))
ATTEMPTS_PER_STEP = 3
_MAX_KEYS = 5000                 # addresses remembered per bucket set
_clock = time.monotonic


class LimitHit(RuntimeError):
    def __init__(self, code: str, message: str, retry_after: int) -> None:
        super().__init__(message)
        self.code = code
        self.retry_after = retry_after


def _now() -> datetime:
    return datetime.now(_PACIFIC)


def seconds_to_reset() -> int:
    now = _now()
    midnight = datetime.combine(now.date() + timedelta(days=1), datetime.min.time(), _PACIFIC)
    return max(60, int(midnight.timestamp() - now.timestamp()))


class Guards:
    def __init__(self) -> None:
        self._hits: OrderedDict[tuple[str, str], deque[float]] = OrderedDict()
        self._attempts: dict[tuple[str, str], int] = defaultdict(int)
        self._day = ""
        self._runs: set[str] = set()
        self._exhausted = False

    def _roll_day(self) -> None:
        today = _now().date().isoformat()
        if today != self._day:
            self._day, self._exhausted = today, False
            self._runs.clear()
            self._attempts.clear()

    def _make_room(self, now: float) -> None:
        """Forget addresses idle for an hour first, then the least recently seen.

        Clearing everything here, as before, let anyone who could appear as
        enough new addresses reset every other visitor's counters.
        """
        if len(self._hits) < _MAX_KEYS:
            return
        for key in [k for k, h in self._hits.items() if not h or now - h[-1] > 3600]:
            del self._hits[key]
        while len(self._hits) >= _MAX_KEYS:
            self._hits.popitem(last=False)

    def check_rate(self, bucket: str, ip: str, limit: int) -> None:
        now = _clock()
        key = (bucket, ip)
        if key in self._hits:
            self._hits.move_to_end(key)
        else:
            self._make_room(now)
            self._hits[key] = deque()
        hits = self._hits[key]
        while hits and now - hits[0] > 3600:
            hits.popleft()
        if len(hits) >= limit:
            wait = int(3600 - (now - hits[0])) + 1
            raise LimitHit("rate_limited",
                           "Too many requests from your network. Try again in "
                           f"{max(1, wait // 60)} minutes.", wait)
        hits.append(now)

    def check_available(self) -> None:
        """Raise if a new live run should not start today."""
        self._roll_day()
        if self._exhausted:
            raise LimitHit("quota_exhausted",
                           "Today's free model quota is used up. It resets at midnight "
                           "Pacific time. The sample results need no quota.",
                           seconds_to_reset())
        if len(self._runs) >= DAILY_RUNS:
            allowed = "one live run" if DAILY_RUNS == 1 else f"{DAILY_RUNS} live runs"
            raise LimitHit("daily_cap",
                           f"The demo allows {allowed} a day, and that limit has been "
                           "reached. It resets at midnight Pacific time. The sample "
                           "results need no quota.", seconds_to_reset())

    def start_step(self, run_id: str, step: str) -> None:
        """Count a run at the first step this instance sees, and bound replays of a step.

        Every step is checked, not only the first. A run can reach an instance
        mid-way (a cold start, or a second instance), where it would otherwise
        skip the daily cap; and after the quota ran out, a step would only call
        the model to be refused. A replayed token is still the run it was: what
        another instance did with it is not visible here (see the module notes).
        """
        self._roll_day()
        if run_id not in self._runs:
            self.check_available()
            self._runs.add(run_id)
        elif self._exhausted:
            self.check_available()
        self._attempts[(run_id, step)] += 1
        if self._attempts[(run_id, step)] > ATTEMPTS_PER_STEP:
            raise LimitHit("too_many_attempts",
                           "This step has been tried too many times today. Start again "
                           "tomorrow.", seconds_to_reset())

    def mark_exhausted(self) -> None:
        self._roll_day()
        self._exhausted = True
