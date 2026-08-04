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
    with pytest.raises(LLMError, match="non-retryable HTTP 401"):
        asyncio.run(client.complete(system="x", user="y", tag="test"))
    assert calls == 1
