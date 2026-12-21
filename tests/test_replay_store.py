"""A shared step store stops a replayed token from spending twice across instances.

An "instance" here is what a cold start gives: its own guards and an empty response
cache. The store is a fake with Redis SET NX semantics; the Upstash client itself is
tested against a mock transport. No network, no model quota.
"""

import asyncio
import json
import logging

import httpx
import pytest
from fastapi.testclient import TestClient

from api import index
from app.config import settings
from app.demo import guards as g
from app.demo import ledger
from test_demo import ORIGIN, FakeProvider, _read, _token_at, live  # noqa: F401 (fixture)

RealAsyncClient = httpx.AsyncClient          # the live fixture swaps it for FakeProvider


class FakeStore:
    def __init__(self):
        self.data: dict[str, str] = {}
        self.down = False

    def _check(self):
        if self.down:
            raise ledger.StoreError("store unreachable (ConnectError)")

    async def claim(self, key, ttl):
        self._check()
        if key in self.data:
            return False
        self.data[key] = ledger.RUNNING
        return True

    async def get(self, key):
        self._check()
        return self.data.get(key)

    async def put(self, key, value, ttl):
        self._check()
        self.data[key] = value

    async def release(self, key):
        self._check()
        self.data.pop(key, None)


@pytest.fixture
def store(monkeypatch):
    s = FakeStore()
    monkeypatch.setattr(index, "store", s)
    return s


@pytest.fixture
def new_instance(monkeypatch, tmp_path):
    count = [0]

    def make():
        count[0] += 1
        monkeypatch.setattr(index, "guards", g.Guards())
        monkeypatch.setattr(settings, "cache_dir", tmp_path / f"cache-{count[0]}")
    return make


def _client():
    return TestClient(index.app, headers=ORIGIN)


def _spend(c, token):
    before = FakeProvider.calls
    r = c.post("/api/demo/step", json={"token": token})
    return r, FakeProvider.calls - before


# -- the fix -------------------------------------------------------------------------
def test_a_replay_on_another_instance_spends_nothing(live, store, new_instance, stem_doc):
    c = _client()
    t = _token_at(c, stem_doc, "assess")
    first, spent = _spend(c, t)
    assert first.status_code == 200 and spent > 0
    for _ in range(3):                                   # three more cold instances
        new_instance()
        again, spent = _spend(c, t)
        assert (again.status_code, spent) == (200, 0)
        assert again.json() == first.json()              # the same answer, from the store


def test_a_whole_run_through_the_store_still_finishes(live, store, stem_doc):
    c = _client()
    body = _read(c, stem_doc).json()
    while not body.get("done"):
        r = c.post("/api/demo/step", json={"token": body["token"]})
        assert r.status_code == 200, r.text
        body = r.json()
    assert body["package"]["classroom_content"]
    assert store.data and all(v.startswith("{") for v in store.data.values())


def test_a_step_that_is_running_is_not_started_twice(live, store, stem_doc):
    c = _client()
    t = _token_at(c, stem_doc, "plan")                   # "plan" is one model request
    FakeProvider.delay = 0.3
    before = FakeProvider.calls

    async def twice():
        async with RealAsyncClient(transport=httpx.ASGITransport(app=index.app),
                                   base_url="http://testserver", headers=ORIGIN) as ac:
            send = lambda: ac.post("/api/demo/step", json={"token": t})
            return await asyncio.gather(send(), send())

    responses = sorted(asyncio.run(twice()), key=lambda r: r.status_code)
    assert [r.status_code for r in responses] == [200, 409]
    error = responses[1].json()["error"]
    assert (error["code"], error["retry"]) == ("step_running", True)
    assert FakeProvider.calls - before == 1


def test_a_claim_held_elsewhere_blocks_the_step(live, store, stem_doc):
    c = _client()
    t = _token_at(c, stem_doc, "plan")
    run_id = next(k for k in store.data).split(":")[3]
    store.data[ledger.step_key(run_id, "plan")] = ledger.RUNNING
    r, spent = _spend(c, t)
    assert (r.status_code, r.json()["error"]["code"], spent) == (409, "step_running", 0)


def test_a_failed_step_releases_its_claim_for_a_retry(live, store, stem_doc):
    c = _client()
    token = _read(c, stem_doc).json()["token"]
    FakeProvider.fail_on = lambda n: (400, {"error": {"message": "bad request"}})
    r = c.post("/api/demo/step", json={"token": token})
    assert (r.status_code, r.json()["error"]["code"]) == (502, "step_failed")
    assert not store.data                                # released
    FakeProvider.fail_on = None
    assert c.post("/api/demo/step", json={"token": r.json()["error"]["token"]}).status_code == 200


def test_a_refused_step_releases_its_claim(live, store, stem_doc):
    c = _client()
    t = _token_at(c, stem_doc, "plan")
    index.guards.mark_exhausted()
    r = c.post("/api/demo/step", json={"token": t})
    assert (r.status_code, r.json()["error"]["code"]) == (429, "quota_exhausted")
    assert ledger.RUNNING not in store.data.values()


def test_a_response_too_large_to_keep_still_stops_replays(live, store, new_instance,
                                                         stem_doc, monkeypatch):
    monkeypatch.setattr(ledger, "MAX_STORED_BYTES", 10)
    c = _client()
    t = _token_at(c, stem_doc, "activities")
    assert c.post("/api/demo/step", json={"token": t}).status_code == 200
    new_instance()
    r, spent = _spend(c, t)
    error = r.json()["error"]
    assert (r.status_code, error["code"], error["retry"], spent) == (409, "step_done", False, 0)


# -- without a store, and with one that is down ----------------------------------------
def test_without_a_store_the_old_per_instance_bound_applies(live, new_instance, stem_doc):
    c = _client()
    assert index.store is None
    assert c.get("/api/health").json()["replay_protection"] == "per-instance"
    t = _token_at(c, stem_doc, "assess")
    assert _spend(c, t)[1] > 0
    new_instance()
    assert _spend(c, t)[1] > 0                          # spends again, as before


def test_health_says_when_replays_are_stopped_everywhere(store):
    assert _client().get("/api/health").json()["replay_protection"] == "shared"


def test_store_down_lets_a_fresh_token_run_and_logs_it(live, store, stem_doc, caplog):
    c = _client()
    t = _token_at(c, stem_doc, "plan")
    store.down = True
    with caplog.at_level(logging.ERROR, logger="tkp.demo.ledger"):
        r, spent = _spend(c, t)
    assert r.status_code == 200 and spent == 1          # a first-time run is not broken
    assert "replay store unavailable" in caplog.text


def test_store_down_refuses_an_old_token_without_spending(live, store, stem_doc, monkeypatch):
    c = _client()
    t = _token_at(c, stem_doc, "plan")
    store.down = True
    monkeypatch.setattr(ledger, "FRESH_TOKEN_SECONDS", -1)   # every token counts as old
    r, spent = _spend(c, t)
    error = r.json()["error"]
    assert (r.status_code, error["code"], error["retry"], spent) == (503, "store_unavailable",
                                                                     True, 0)


# -- the Upstash client ----------------------------------------------------------------
URL, SECRET = "https://example-db.upstash.io", "not-a-real-token"


def _upstash(handler):
    return ledger.UpstashStore(URL + "/", SECRET, transport=httpx.MockTransport(handler))


def test_upstash_commands_are_json_arrays_with_a_bearer_token():
    sent = []

    def handler(request):
        sent.append((request.method, str(request.url), request.headers["authorization"],
                     json.loads(request.content)))
        replies = {"SET": "OK", "GET": "running", "DEL": 1}
        return httpx.Response(200, json={"result": replies[json.loads(request.content)[0]]})

    s = _upstash(handler)
    assert asyncio.run(s.claim("k", 330)) is True
    assert asyncio.run(s.get("k")) == "running"
    asyncio.run(s.put("k", "{}", 86400))
    asyncio.run(s.release("k"))
    assert sent == [
        ("POST", URL, f"Bearer {SECRET}", ["SET", "k", "running", "NX", "EX", "330"]),
        ("POST", URL, f"Bearer {SECRET}", ["GET", "k"]),
        ("POST", URL, f"Bearer {SECRET}", ["SET", "k", "{}", "EX", "86400"]),
        ("POST", URL, f"Bearer {SECRET}", ["DEL", "k"]),
    ]


def test_upstash_claim_on_an_existing_key_is_refused():
    s = _upstash(lambda r: httpx.Response(200, json={"result": None}))
    assert asyncio.run(s.claim("k", 330)) is False


@pytest.mark.parametrize("reply", [
    httpx.Response(400, json={"error": "ERR wrong number of arguments"}),
    httpx.Response(401, json={"error": "WRONGPASS invalid password"}),
    httpx.Response(200, text="not json"),
    httpx.Response(502, text="bad gateway"),
], ids=["400", "401", "not-json", "502"])
def test_upstash_errors_become_store_errors_without_the_token(reply):
    with pytest.raises(ledger.StoreError) as caught:
        asyncio.run(_upstash(lambda r: reply).get("k"))
    assert SECRET not in str(caught.value)


def test_an_unreachable_upstash_is_a_store_error():
    def handler(request):
        raise httpx.ConnectError("no route", request=request)
    with pytest.raises(ledger.StoreError, match="unreachable"):
        asyncio.run(_upstash(handler).claim("k", 330))


def test_the_store_is_configured_by_either_pair_of_names(monkeypatch):
    for name in ("UPSTASH_REDIS_REST_URL", "UPSTASH_REDIS_REST_TOKEN",
                 "KV_REST_API_URL", "KV_REST_API_TOKEN"):
        monkeypatch.setenv(name, "")
    assert ledger.from_env() is None
    monkeypatch.setenv("UPSTASH_REDIS_REST_URL", URL)
    assert ledger.from_env() is None                     # a URL alone is not enough
    monkeypatch.setenv("UPSTASH_REDIS_REST_TOKEN", SECRET)
    assert ledger.from_env().url == URL
    monkeypatch.setenv("UPSTASH_REDIS_REST_URL", "  ")
    monkeypatch.setenv("UPSTASH_REDIS_REST_TOKEN", "")
    monkeypatch.setenv("KV_REST_API_URL", URL + "/")     # the Marketplace integration's names
    monkeypatch.setenv("KV_REST_API_TOKEN", SECRET)
    assert ledger.from_env().url == URL
