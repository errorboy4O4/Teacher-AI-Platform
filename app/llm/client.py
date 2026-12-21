"""Provider-agnostic LLM client for OpenAI-compatible endpoints.

Supports:
  * RoutLLM  -> https://routllm.pro/v1
  * OpenAI   -> https://api.openai.com/v1
  * OpenRouter / Groq / Gemini OpenAI-compat endpoints

Features:
  * exponential backoff with jitter on 429 / 5xx / timeouts
  * on-disk response cache keyed by provider + model + prompt
  * token + cost accounting
  * bounded-concurrency async fan-out
  * deterministic offline mock provider when no API key is set
  * semaphore recreated per event loop
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import random
import time
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterator, Optional

import httpx

from app.config import Settings, settings as default_settings

log = logging.getLogger("tkp.llm")

RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    """Raised when a call fails after exhausting retries.

    fallbackable=True means the failure was retryable exhaustion (429/5xx/
    timeout), so trying another model may succeed. False means the request
    itself is broken (bad key, bad payload) - switching models will not help.

    ``reason`` is set when the caller can act on it: "daily_quota",
    "rate_limit" or "time_budget".
    """

    def __init__(self, message: str, *, fallbackable: bool = True,
                 reason: str = "") -> None:
        super().__init__(message)
        self.fallbackable = fallbackable
        self.reason = reason


def _limit_reason(response: httpx.Response | None) -> str:
    """Tell a spent daily quota (waiting seconds is useless) from a busy minute."""
    if response is None or response.status_code != 429:
        return ""
    body = response.text.lower()
    return "daily_quota" if "perday" in body or "per day" in body else "rate_limit"


@dataclass
class LLMUsage:
    calls: int = 0
    cached: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    retries: int = 0
    # Which model answered each request (cache hits included). With a fallback
    # chain this can differ from the configured model.
    by_model: Counter[str] = field(default_factory=Counter)

    def merge(self, other: "LLMUsage") -> None:
        self.calls += other.calls
        self.cached += other.cached
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.retries += other.retries
        self.by_model += other.by_model

    def cost(self, s: Settings) -> Optional[float]:
        """USD estimate, or None when it cannot be known.

        LLM_PRICE_IN / LLM_PRICE_OUT describe LLM_MODEL, so there is no honest
        figure if a strong-tier or fallback model answered any request.
        """
        if s.price_in_per_m is None or s.price_out_per_m is None:
            return None
        if set(self.by_model) - {s.model}:
            return None
        return (self.prompt_tokens / 1e6) * s.price_in_per_m + (
            self.completion_tokens / 1e6
        ) * s.price_out_per_m

    def snapshot(self) -> "LLMUsage":
        return replace(self, by_model=Counter(self.by_model))

    def delta(self, before: "LLMUsage") -> "LLMUsage":
        return LLMUsage(
            calls=self.calls - before.calls,
            cached=self.cached - before.cached,
            prompt_tokens=self.prompt_tokens - before.prompt_tokens,
            completion_tokens=self.completion_tokens - before.completion_tokens,
            retries=self.retries - before.retries,
            by_model=self.by_model - before.by_model,
        )


class LLMClient:
    def __init__(self, settings: Settings | None = None) -> None:
        self.s = settings or default_settings
        self.usage = LLMUsage()
        # Optional time.monotonic() after which no request may still be running.
        self.deadline: float | None = None
        # Why the last call gave up (an LLMError reason). Stages swallow LLMErrors
        # to stay degradable, so callers that must stop on quota read it here.
        self.stop_reason = ""
        self._sem: asyncio.Semaphore | None = None
        self._sem_loop = None
        self._cache_dir = Path(self.s.cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._mock = None
        if self.s.use_mock:
            from app.llm.mock import MockProvider

            self._mock = MockProvider()
            log.warning(
                "No LLM_API_KEY found (or TKP_OFFLINE=1). "
                "Using the deterministic mock provider - output is structurally "
                "valid but NOT real generation."
            )

    def _get_semaphore(self) -> asyncio.Semaphore:
        """Create one semaphore for the current asyncio event loop.

        The module-level client can outlive a loop, for example across
        asyncio.run calls. asyncio synchronization primitives must not be
        reused across loops.
        """
        loop = asyncio.get_running_loop()
        if self._sem is None or self._sem_loop is not loop:
            self._sem = asyncio.Semaphore(self.s.max_concurrency)
            self._sem_loop = loop
        return self._sem

    @property
    def backend_name(self) -> str:
        return "mock:deterministic" if self._mock else f"{self.s.base_url} :: {self.s.model}"

    def _cache_key(self, payload: dict[str, Any]) -> Path:
        # Provider mode is part of the cache identity. A mock run must never
        # satisfy a later real-provider run with the same prompt/model.
        cache_payload = {
            **payload,
            "provider_mode": "mock" if self._mock is not None else self.s.base_url,
        }
        blob = json.dumps(cache_payload, sort_keys=True, ensure_ascii=False)
        digest = hashlib.sha256(blob.encode()).hexdigest()[:32]
        return self._cache_dir / f"{digest}.json"

    async def complete(
        self,
        *,
        system: str,
        user: str,
        tier: str = "fast",
        json_mode: bool = True,
        temperature: float | None = None,
        max_tokens: int | None = None,
        tag: str = "",
    ) -> str:
        """Single completion. Returns raw assistant text."""
        model = self.s.resolve_model(tier)
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.s.temperature if temperature is None else temperature,
            "max_tokens": max_tokens or self.s.max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        cache_path = self._cache_key(payload)
        if cache_path.exists():
            self.usage.cached += 1
            log.debug("cache hit  %s  (%s)", tag, cache_path.name)
            entry = json.loads(cache_path.read_text())
            if entry.get("model"):
                self.usage.by_model[entry["model"]] += 1
            return entry["content"]

        if self._mock is not None:
            content = self._mock.generate(system=system, user=user, tag=tag)
            cache_path.write_text(json.dumps({"content": content}))
            self.usage.calls += 1
            return content

        try:
            content, answered_by = await self._post_with_fallback(payload, tag=tag, tier=tier)
        except LLMError as exc:
            self.stop_reason = exc.reason or self.stop_reason
            raise
        self.usage.by_model[answered_by] += 1
        # The key names the primary model; the entry names the one that answered.
        cache_path.write_text(json.dumps({"content": content, "model": answered_by}))
        return content

    async def _post_with_fallback(
        self, payload: dict[str, Any], tag: str, tier: str = "fast"
    ) -> tuple[str, str]:
        """Try each model in the chain; move on when one is rate-limited or down.

        Returns (content, model that answered).
        """
        chain = self.s.model_chain(tier)
        last_err: Exception | None = None
        for i, model in enumerate(chain):
            try:
                return await self._post_with_retry({**payload, "model": model}, tag=tag), model
            except LLMError as exc:
                if not exc.fallbackable:
                    raise  # bad key/payload: another model will not help
                last_err = exc
                if i < len(chain) - 1:
                    log.warning(
                        "model %s failed for tag=%s, falling back to %s (%s)",
                        model, tag, chain[i + 1], exc,
                    )
        raise last_err or LLMError(f"no models configured for tag={tag!r}")

    async def _post_with_retry(self, payload: dict[str, Any], tag: str) -> str:
        url = f"{self.s.base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.s.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/teacher-ai-platform",
            "X-Title": "Teacher AI Platform",
        }
        last_err: Exception | None = None
        reason = ""

        async with self._get_semaphore():
            for attempt in range(self.s.max_retries + 1):
                left = None if self.deadline is None else self.deadline - time.monotonic()
                if left is not None and left <= 1:
                    raise LLMError(f"time budget used up before tag={tag!r} finished",
                                   fallbackable=False, reason="time_budget")
                try:
                    async with httpx.AsyncClient(timeout=self.s.request_timeout) as client:
                        t0 = time.perf_counter()
                        # httpx times out per read; the deadline bounds the whole call.
                        async with asyncio.timeout(left):
                            r = await client.post(url, headers=headers, json=payload)

                    if r.status_code in RETRYABLE_STATUS:
                        # The body stays in the log: errors reach users and manifests.
                        log.warning("provider answered %s for tag=%s: %s",
                                    r.status_code, tag, r.text[:300])
                        raise httpx.HTTPStatusError(
                            f"retryable status {r.status_code}",
                            request=r.request,
                            response=r,
                        )
                    r.raise_for_status()
                    data = r.json()
                    usage = data.get("usage") or {}
                    self.usage.calls += 1
                    tokens_in = int(usage.get("prompt_tokens", 0))
                    # Gemini bills hidden thinking as output but leaves it out of
                    # completion_tokens; it only shows up in total_tokens.
                    tokens_out = max(int(usage.get("completion_tokens", 0)),
                                     int(usage.get("total_tokens", 0)) - tokens_in)
                    self.usage.prompt_tokens += tokens_in
                    self.usage.completion_tokens += tokens_out
                    log.info(
                        "llm ok  tag=%s model=%s %.1fs in=%s out=%s",
                        tag,
                        payload["model"],
                        time.perf_counter() - t0,
                        tokens_in,
                        tokens_out,
                    )
                    choice = data["choices"][0]
                    if choice.get("finish_reason") == "length":
                        # JSON repair would turn this into valid-looking output
                        # with the tail missing, so refuse it.
                        raise LLMError(
                            f"reply for tag={tag!r} was cut off at {payload['max_tokens']} "
                            "tokens (thinking included); raise LLM_MAX_TOKENS",
                            fallbackable=False,
                        )
                    return choice["message"].get("content") or ""
                except LLMError:
                    raise
                except TimeoutError as exc:      # our deadline, not httpx's timeout
                    raise LLMError(f"time budget used up during tag={tag!r}",
                                   fallbackable=False, reason="time_budget") from exc
                except httpx.HTTPStatusError as exc:
                    status = exc.response.status_code if exc.response is not None else None
                    if status not in RETRYABLE_STATUS:
                        if exc.response is not None:
                            log.warning("provider answered %s for tag=%s: %s",
                                        status, tag, exc.response.text[:500])
                        raise LLMError(
                            f"non-retryable HTTP {status} for tag={tag!r}",
                            fallbackable=False,
                        ) from exc
                    last_err = exc
                    reason = _limit_reason(exc.response)
                    # A spent daily quota will not come back in a few seconds.
                    if attempt >= self.s.max_retries or reason == "daily_quota":
                        break
                    self.usage.retries += 1
                    backoff = min(2 ** attempt, 8) + random.uniform(0, 0.75)
                    log.warning(
                        "llm retry %d/%d tag=%s after %.1fs (%s)",
                        attempt + 1,
                        self.s.max_retries,
                        tag,
                        backoff,
                        exc,
                    )
                    await asyncio.sleep(backoff)
                except (httpx.TimeoutException, httpx.NetworkError) as exc:
                    last_err = exc
                    if attempt >= self.s.max_retries:
                        break
                    self.usage.retries += 1
                    backoff = min(2 ** attempt, 8) + random.uniform(0, 0.75)
                    log.warning(
                        "llm retry %d/%d tag=%s after %.1fs (%s)",
                        attempt + 1,
                        self.s.max_retries,
                        tag,
                        backoff,
                        exc,
                    )
                    await asyncio.sleep(backoff)
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
                    reason = ""
                    reason = ""
                    if attempt >= self.s.max_retries:
                        break
                    self.usage.retries += 1
                    backoff = min(2 ** attempt, 8) + random.uniform(0, 0.75)
                    log.warning(
                        "llm retry %d/%d tag=%s after %.1fs (%s)",
                        attempt + 1,
                        self.s.max_retries,
                        tag,
                        backoff,
                        exc,
                    )
                    await asyncio.sleep(backoff)

        raise LLMError(f"LLM call failed for tag={tag!r}: {last_err}", reason=reason)

    async def gather(self, coros: list[Any]) -> list[Any]:
        """Run generation coroutines concurrently, isolating per-item failures."""
        return await asyncio.gather(*coros, return_exceptions=True)


_client: Optional[LLMClient] = None
_scoped: ContextVar[Optional[LLMClient]] = ContextVar("tkp_llm", default=None)


@contextmanager
def use_llm(client: LLMClient) -> Iterator[LLMClient]:
    """Make ``get_llm()`` return this client inside the block (tasks included).

    One process can serve several people at once; sharing the module-level
    client would mix their token counts in each other's manifests.
    """
    token = _scoped.set(client)
    try:
        yield client
    finally:
        _scoped.reset(token)


def get_llm(settings: Settings | None = None) -> LLMClient:
    global _client
    scoped = _scoped.get()
    if scoped is not None and settings is None:
        return scoped
    if _client is None or settings is not None:
        _client = LLMClient(settings)
    return _client
