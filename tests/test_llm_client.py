import asyncio
import json
from pathlib import Path

import httpx
import pytest

from app.config import Settings
from app.llm.client import LLMClient, LLMError


def test_cache_key_separates_mock_and_real(tmp_path):
    mock_settings = Settings(offline=True, cache_dir=tmp_path)
    real_settings = Settings(api_key="key", offline=False, cache_dir=tmp_path)
    mock = LLMClient(mock_settings)
    real = LLMClient(real_settings)
    payload = {"model": "x", "messages": [], "temperature": 0, "max_tokens": 10}
    assert mock._cache_key(payload) != real._cache_key(payload)


def test_non_retryable_http_error_fails_fast(monkeypatch, tmp_path):
    s = Settings(api_key="key", offline=False, cache_dir=tmp_path, max_retries=5)
    client = LLMClient(s)
    calls = 0

    async def fake_post(*args, **kwargs):
        nonlocal calls
        calls += 1
        request = httpx.Request("POST", "https://example.test")
        response = httpx.Response(401, request=request, text="bad key")
        raise httpx.HTTPStatusError("401", request=request, response=response)

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        post = fake_post

    monkeypatch.setattr("httpx.AsyncClient", FakeAsyncClient)
    with pytest.raises(LLMError, match="non-retryable HTTP 401") as caught:
        asyncio.run(client.complete(system="x", user="y", tag="test"))
    assert calls == 1
    # The provider's reply stays in the log: errors reach manifests and HTTP clients.
    assert "bad key" not in str(caught.value)


class FlakyProvider:
    """Stands in for httpx.AsyncClient: some models are out of quota."""
    exhausted: set[str] = set()
    called: list[str] = []

    def __init__(self, *args, **kwargs): pass
    async def __aenter__(self): return self
    async def __aexit__(self, *args): pass

    async def post(self, url, headers=None, json=None):
        model = json["model"]
        self.called.append(model)
        request = httpx.Request("POST", url)
        if model in self.exhausted:
            return httpx.Response(429, request=request, text="quota")
        return httpx.Response(200, request=request, json={
            "choices": [{"message": {"content": "{}"}}],
            "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 0}})


def _client(monkeypatch, tmp_path, exhausted=(), **kw):
    monkeypatch.setattr("httpx.AsyncClient", FlakyProvider)
    monkeypatch.setattr(FlakyProvider, "exhausted", set(exhausted))
    monkeypatch.setattr(FlakyProvider, "called", [])
    opts = dict(api_key="key", offline=False, cache_dir=tmp_path, max_retries=0, model="fast",
                strong_model="strong", fallback_models=["backup"],
                price_in_per_m=1.0, price_out_per_m=1.0)
    return LLMClient(Settings(**(opts | kw)))


def test_strong_tier_calls_the_strong_model(monkeypatch, tmp_path):
    """Regression: the fallback chain was always built for the fast tier, so the
    strong model was never called although the manifest named it."""
    c = _client(monkeypatch, tmp_path)
    asyncio.run(c.complete(system="x", user="y", tier="strong"))
    assert FlakyProvider.called == ["strong"]
    assert dict(c.usage.by_model) == {"strong": 1}


def test_usage_names_the_fallback_that_answered_even_from_cache(monkeypatch, tmp_path):
    c = _client(monkeypatch, tmp_path, exhausted={"fast"})
    asyncio.run(c.complete(system="x", user="y"))
    assert FlakyProvider.called == ["fast", "backup"]
    before = c.usage.snapshot()
    assert dict(before.by_model) == {"backup": 1}
    asyncio.run(c.complete(system="x", user="y"))              # cache hit
    delta = c.usage.delta(before)
    assert delta.cached == 1 and dict(delta.by_model) == {"backup": 1}


def test_no_cost_when_a_model_without_a_known_price_answered(monkeypatch, tmp_path):
    """LLM_PRICE_IN/OUT describe LLM_MODEL only."""
    c = _client(monkeypatch, tmp_path)
    asyncio.run(c.complete(system="x", user="y"))
    assert c.usage.cost(c.s) == 1.0
    asyncio.run(c.complete(system="x", user="y", tier="strong"))
    assert c.usage.cost(c.s) is None


def _reply(monkeypatch, tmp_path, message, finish, usage):
    class Provider(FlakyProvider):
        async def post(self, url, headers=None, json=None):
            self.called.append(json["model"])
            return httpx.Response(200, request=httpx.Request("POST", url), json={
                "choices": [{"message": message, "finish_reason": finish}], "usage": usage})
    c = _client(monkeypatch, tmp_path, max_retries=3)
    monkeypatch.setattr("httpx.AsyncClient", Provider)
    return c


def test_hidden_thinking_tokens_are_counted_as_output(monkeypatch, tmp_path):
    """Gemini bills thinking as output but reports it only in total_tokens."""
    c = _reply(monkeypatch, tmp_path, {"content": "{}"}, "stop",
               {"prompt_tokens": 22, "completion_tokens": 63, "total_tokens": 362})
    asyncio.run(c.complete(system="x", user="y"))
    assert (c.usage.prompt_tokens, c.usage.completion_tokens) == (22, 340)


@pytest.mark.parametrize("message", [{}, {"content": '{"items": [1, 2'}])
def test_truncated_reply_fails_loudly_instead_of_being_repaired(monkeypatch, tmp_path, message):
    c = _reply(monkeypatch, tmp_path, message, "length",
               {"prompt_tokens": 22, "completion_tokens": 0, "total_tokens": 98})
    with pytest.raises(LLMError, match="LLM_MAX_TOKENS"):
        asyncio.run(c.complete(system="x", user="y"))
    assert len(FlakyProvider.called) == 1          # no identical retries
    assert list(tmp_path.glob("*.json")) == []     # and nothing cached
    assert c.usage.completion_tokens == 76         # still paid for
