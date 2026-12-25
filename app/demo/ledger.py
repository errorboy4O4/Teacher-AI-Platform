"""Step completion shared between instances, so a replayed token cannot spend twice.

The run's state travels in a signed token and nothing else is kept, so without
shared state an earlier token is a valid run on any instance that has not seen
it. With a Redis store (Upstash, over its REST API) each step of each run is
claimed once, across all instances:

    key    tkp:demo:step:<run_id>:<step>       run_id is random per upload
    claim  SET key "running" NX EX 330         longer than a step can live (300 s)
    done   SET key <response JSON> EX 86400    a token, so any replay, dies in 24 h

A replay finds the stored response and gets it back without a model call. A
second request while the first runs gets a retryable "in progress". A step that
fails or is refused releases its claim, so it can be retried as before.

The store is optional. Without UPSTASH_REDIS_REST_URL and UPSTASH_REDIS_REST_TOKEN
(or the KV_REST_API_* names the Vercel Marketplace integration sets) every
step goes ahead, protected per instance only, exactly as before.

If the store is set but does not answer: a token issued in the last 15 minutes
runs with per-instance protection only, and the error is logged. A visitor's own
run always presents fresh tokens, since the browser sends each one straight back,
so a first-time run is never broken. An older token, which is what a replay
uses, is refused with a retryable 503 and spends nothing.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import httpx

from app.demo import token as tokens
from app.limits import MB

log = logging.getLogger("tkp.demo.ledger")

KEY_PREFIX = "tkp:demo:step:"
RUNNING = "running"
DONE = "done"                              # finished, response too large to keep
RUNNING_TTL = 330
DONE_TTL = tokens.MAX_AGE_SECONDS
FRESH_TOKEN_SECONDS = 15 * 60              # trusted while the store is down
MAX_STORED_BYTES = 8 * MB                  # Upstash's free plan refuses requests over 10 MB
TIMEOUT_SECONDS = 2.0


class StoreError(RuntimeError):
    """The store could not be reached or refused the command. Never holds the token."""


class Store(Protocol):
    async def claim(self, key: str, ttl: int) -> bool: ...
    async def get(self, key: str) -> str | None: ...
    async def put(self, key: str, value: str, ttl: int) -> None: ...
    async def release(self, key: str) -> None: ...


class UpstashStore:
    """Upstash Redis over REST: a command is a JSON array POSTed to the database URL."""

    def __init__(self, url: str, token: str,
                 transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.url, self._token, self._transport = url.rstrip("/"), token, transport

    async def _call(self, *command: Any) -> Any:
        try:
            async with httpx.AsyncClient(timeout=TIMEOUT_SECONDS,
                                         transport=self._transport) as client:
                r = await client.post(self.url, json=[str(part) for part in command],
                                      headers={"Authorization": f"Bearer {self._token}"})
        except httpx.HTTPError as exc:
            raise StoreError(f"store unreachable ({type(exc).__name__})") from exc
        try:
            body = r.json()
        except ValueError:
            body = None
        if r.status_code != 200 or not isinstance(body, dict) or "result" not in body:
            raise StoreError(f"store refused {command[0]} with HTTP {r.status_code}")
        return body["result"]

    async def claim(self, key: str, ttl: int) -> bool:
        return await self._call("SET", key, RUNNING, "NX", "EX", ttl) == "OK"

    async def get(self, key: str) -> str | None:
        return await self._call("GET", key)

    async def put(self, key: str, value: str, ttl: int) -> None:
        await self._call("SET", key, value, "EX", ttl)

    async def release(self, key: str) -> None:
        await self._call("DEL", key)


def from_env() -> UpstashStore | None:
    """The configured store, or None. The Marketplace integration uses the KV_ names."""
    for prefix in ("UPSTASH_REDIS_REST_", "KV_REST_API_"):
        url = os.getenv(prefix + "URL", "").strip()
        token = os.getenv(prefix + "TOKEN", "").strip()
        if url and token:
            return UpstashStore(url, token)
    return None


def step_key(run_id: str, step: str) -> str:
    return f"{KEY_PREFIX}{run_id}:{step}"


@dataclass
class Claim:
    outcome: Literal["go", "done", "running", "unavailable"]
    key: str | None = None                 # set when this request holds the claim
    response: dict[str, Any] | None = None  # the stored response, for "done"


async def begin(store: Store | None, run_id: str, step: str, *, token_age: float) -> Claim:
    """Claim the step before any model call, or say why it must not run now."""
    if store is None:
        return Claim("go")
    key = step_key(run_id, step)
    try:
        if await store.claim(key, RUNNING_TTL):
            return Claim("go", key)
    except StoreError as exc:
        if token_age <= FRESH_TOKEN_SECONDS:
            log.error("replay store unavailable (%s): step %s of run %s runs with "
                      "per-instance protection only", exc, step, run_id)
            return Claim("go")
        log.error("replay store unavailable (%s): refusing a %.0f s old token for step %s",
                  exc, token_age, step)
        return Claim("unavailable")
    # A rejected claim is proof another worker owns or finished this step.
    # A failed lookup must never authorize a second spend.
    try:
        value = await store.get(key)
    except StoreError:
        return Claim("unavailable")
    if value is None or value == RUNNING:  # None: released between the two calls
        return Claim("running")
    if value == DONE:
        return Claim("done")
    return Claim("done", response=json.loads(value))


async def finish(store: Store | None, claim: Claim, response: dict[str, Any]) -> None:
    """Keep the response for replays. Best effort: the step has already been paid for."""
    if store is None or claim.key is None:
        return
    value = json.dumps(response, separators=(",", ":"), ensure_ascii=False)
    error: StoreError | None = None
    for stored in ([value] if len(value.encode()) <= MAX_STORED_BYTES else []) + [DONE]:
        try:
            await store.put(claim.key, stored, DONE_TTL)
            return
        except StoreError as exc:
            error = exc
    log.error("could not record %s as done (%s): replays are told it is running for "
              "up to %d s, and could run it again after that", claim.key, error, RUNNING_TTL)


async def abandon(store: Store | None, claim: Claim | None) -> None:
    """Release a claim whose step did not finish, so it can be retried."""
    if store is None or claim is None or claim.key is None:
        return
    try:
        await store.release(claim.key)
    except StoreError as exc:
        log.error("could not release %s (%s): it frees itself within %d s",
                  claim.key, exc, RUNNING_TTL)
