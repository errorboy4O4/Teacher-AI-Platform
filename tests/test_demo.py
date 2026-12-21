"""The hosted demo: the pipeline split over short requests, and its API.

``FakeProvider`` stands in for the model at the HTTP layer, so the real client,
retries, deadline and token accounting run without spending any quota.
"""

import asyncio
import json
import re
import time
from datetime import timedelta
from pathlib import Path
from typing import Callable

import httpx
import pytest
from fastapi.testclient import TestClient

from api import index
from app.config import settings
from app.demo import guards as g
from app.demo import steps, token
from app.llm.client import LLMClient, use_llm
from app.llm.mock import MockProvider
from app.orchestrator.graph import run_pipeline
from app.orchestrator.state import TeachingPreferences
from app.schemas.package import TeacherKnowledgePackage

ROOT = Path(__file__).resolve().parents[1]

ORIGIN = {"Origin": "http://testserver"}
DAILY_429 = {"error": {"message": "Generate content requests per day limit exceeded"}}


class FakeProvider:
    """Answers with schema-valid mock content. Configure through class attributes."""

    delay = 0.0
    fail_on: Callable[[int], tuple[int, dict] | None] | None = None   # by call number
    calls = 0

    def __init__(self, **_):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return False

    async def post(self, url, headers=None, json=None):
        cls = FakeProvider
        cls.calls += 1
        number = cls.calls
        await asyncio.sleep(cls.delay)
        request = httpx.Request("POST", url)
        failure = cls.fail_on(number) if cls.fail_on else None
        if failure:
            return httpx.Response(failure[0], json=failure[1], request=request)
        return httpx.Response(200, request=request, json={
            "choices": [{"finish_reason": "stop",
                         "message": {"content": _answer(json["messages"][1]["content"])}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 130}})


def _answer(prompt: str) -> str:
    start = prompt.rindex("\n---\n")
    schema, _ = json.JSONDecoder().raw_decode(prompt[prompt.index("{", start):])
    reply = json.loads(MockProvider().synthesize(schema, context=prompt[:start], tag=""))
    if prompt.startswith("Design the teaching sequence"):
        first = reply["periods"][0]                 # the mock plans 2; use the maximum
        reply["periods"] = [first | {"period_number": i + 1, "title": f"Lesson {i + 1}"}
                            for i in range(steps.MAX_PERIODS)]
    elif period := re.search(r"Set period_number to (\d+)", prompt):
        reply["period_number"] = int(period[1])
        reply["entry_ticket"] = f"Entry ticket for period {period[1]}."
    return json.dumps(reply)


@pytest.fixture
def live(monkeypatch, tmp_path):
    """A keyed deployment whose provider is FakeProvider."""
    FakeProvider.delay, FakeProvider.fail_on, FakeProvider.calls = 0.0, None, 0
    for name, value in {"offline": False, "api_key": "test-key-not-real", "model": "m1",
                        "fallback_models": [], "strong_model": "", "max_concurrency": 1,
                        "cache_dir": tmp_path / "cache", "output_dir": tmp_path / "out",
                        "price_in_per_m": 1.0, "price_out_per_m": 2.0,
                        "embedding_backend": "local"}.items():
        monkeypatch.setattr(settings, name, value)
    monkeypatch.setattr("app.llm.client.httpx.AsyncClient", FakeProvider)
    monkeypatch.setattr(index, "guards", g.Guards())


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(index, "guards", g.Guards())
    return TestClient(index.app, headers=ORIGIN)


def _read(client, path, name=None):
    return client.post("/api/demo/read", files={"file": (name or path.name, path.read_bytes())})


def _finish(client, body):
    """Drive a run the way the browser does. Returns (step ids, last response)."""
    seen = []
    while not body.get("done"):
        seen.append(body["steps"][0]["id"])
        r = client.post("/api/demo/step", json={"token": body["token"]})
        assert r.status_code == 200, r.text
        body = r.json()
    return seen, body


async def _run_all(path):
    run = await steps.read_document(path)
    while True:
        # Through the token every time, as in production.
        run = steps.DemoRun.load(token.unseal(token.seal(run.dump())))
        result = await steps.run_step(run)
        if result is not None:
            return result


# -- same pipeline, different executor ---------------------------------------
@pytest.mark.parametrize("fixture", ["stem_doc", "humanities_doc"])
def test_stepwise_run_produces_the_same_package_as_a_local_run(fixture, request):
    doc = request.getfixturevalue(fixture)
    local = asyncio.run(run_pipeline(
        str(doc), prefs=TeachingPreferences(max_periods=steps.MAX_PERIODS)))
    stepwise = asyncio.run(_run_all(doc))["package"]
    expected = local.artifacts["package"].model_dump(mode="json")
    run_a, run_b = expected.pop("run"), stepwise.pop("run")

    assert stepwise == expected      # content, citations, scores, verdict, flagged claims
    assert run_b["orchestrator"] == "stage-groups" != run_a["orchestrator"]
    assert [t["stage"] for t in run_b["stage_timings"]] == \
           [t["stage"] for t in run_a["stage_timings"]]
    assert run_b["model"] == run_a["model"] == "mock:deterministic"


def test_lessons_split_over_requests_match_a_local_run(live, stem_doc):
    """Same check with six periods, so stage 5 really takes two requests."""
    async def local():
        with use_llm(LLMClient()):
            return await run_pipeline(
                str(stem_doc), prefs=TeachingPreferences(max_periods=steps.MAX_PERIODS))

    expected = asyncio.run(local()).artifacts["package"].model_dump(mode="json")
    settings.cache_dir = settings.cache_dir.with_name("cache-2")     # no reuse between the two
    stepwise = asyncio.run(_run_all(stem_doc))["package"]
    runs = expected.pop("run"), stepwise.pop("run")
    assert stepwise == expected
    assert [c["period_number"] for c in stepwise["classroom_content"]] == [1, 2, 3, 4, 5, 6]
    assert FakeProvider.calls == 26
    for key in ("models_used", "estimated_cost_usd", "embedding_backend"):
        assert runs[0][key] == runs[1][key]
    for a, b in zip(*(r["stage_timings"] for r in runs)):
        assert a | {"seconds": 0} == b | {"seconds": 0}


def test_manifest_counts_every_request_across_steps(live, stem_doc):
    package = TeacherKnowledgePackage.model_validate(asyncio.run(_run_all(stem_doc))["package"])
    run = package.run
    calls = sum(t.llm_calls for t in run.stage_timings)
    assert calls == FakeProvider.calls == run.models_used["m1"]
    assert sum(t.completion_tokens for t in run.stage_timings) == 30 * calls
    assert run.estimated_cost_usd == pytest.approx(calls * (100 * 1 + 30 * 2) / 1e6)


def test_request_estimate_matches_a_six_period_run(stem_doc):
    run = asyncio.run(steps.read_document(stem_doc))
    assert steps.estimate_requests(run.state) == 13       # what both live samples used


def test_two_visitors_do_not_share_token_counts(live, stem_doc, humanities_doc):
    FakeProvider.delay = 0.01

    async def both():
        return await asyncio.gather(_run_all(stem_doc), _run_all(humanities_doc))

    a, b = asyncio.run(both())
    used = [r["package"]["run"]["models_used"]["m1"] for r in (a, b)]
    assert sum(used) == FakeProvider.calls
    for r, n in zip((a, b), used):
        assert sum(t["llm_calls"] for t in r["package"]["run"]["stage_timings"]) == n


# -- time and quota ----------------------------------------------------------
def test_a_slow_model_is_stopped_inside_the_budget(live, monkeypatch, stem_doc):
    monkeypatch.setattr(steps, "STEP_BUDGET_SECONDS", 1.6)
    run = asyncio.run(steps.read_document(stem_doc))
    FakeProvider.delay = 5.0
    t0 = time.perf_counter()
    with pytest.raises(steps.StepStopped) as stopped:
        asyncio.run(steps.run_step(run))
    assert stopped.value.reason == "time_budget"
    assert time.perf_counter() - t0 < 4
    assert stopped.value.run.step == "understand"         # nothing was skipped


def test_quota_mid_step_keeps_the_run_and_its_spent_tokens(live, stem_doc, monkeypatch):
    c = TestClient(index.app, headers=ORIGIN)
    body = _read(c, stem_doc).json()
    for _ in range(2):                                    # understand, plan: 3 calls
        body = c.post("/api/demo/step", json={"token": body["token"]}).json()
    assert body["steps"][0] == {"id": "teach-1", "periods": [1, 3]}

    FakeProvider.fail_on = lambda n: (429, DAILY_429) if n >= 5 else None
    r = c.post("/api/demo/step", json={"token": body["token"]})
    error = r.json()["error"]
    assert (r.status_code, error["code"], error["retry"]) == (429, "quota_exhausted", True)
    # One request per remaining period: a spent daily quota is not hammered.
    assert FakeProvider.calls == 6
    assert "used up" in c.get("/api/health").json()["unavailable"]

    # Until the reset, the run waits instead of calling the model to be refused.
    r = c.post("/api/demo/step", json={"token": error["token"]})
    assert (r.status_code, r.json()["error"]["code"]) == (429, "quota_exhausted")
    assert FakeProvider.calls == 6

    tomorrow = g._now() + timedelta(days=1)               # quota is back after the reset
    monkeypatch.setattr(g, "_now", lambda: tomorrow)
    FakeProvider.fail_on = None
    _, done = _finish(c, {"token": error["token"], "steps": body["steps"]})
    package = done["package"]
    assert len(package["classroom_content"]) == package["teaching_plan"]["period_count"]
    assert not any(i["check"] == "stage_failure" for i in package["validation"]["issues"])
    stage = {t["stage"]: t for t in package["run"]["stage_timings"]}["content_generation"]
    periods = package["teaching_plan"]["period_count"]
    # The period that succeeded before the quota ran out is paid for once, then cached.
    assert (stage["llm_calls"], stage["cached"]) == (periods, 1)


def test_a_failed_optional_stage_is_reported_not_hidden(live, stem_doc):
    c = TestClient(index.app, headers=ORIGIN)
    body = _read(c, stem_doc).json()
    while body["steps"][0]["id"] != "activities":
        body = c.post("/api/demo/step", json={"token": body["token"]}).json()
    FakeProvider.fail_on = lambda n: (400, {"error": {"message": "bad request"}})
    body = c.post("/api/demo/step", json={"token": body["token"]}).json()
    FakeProvider.fail_on = None
    _, done = _finish(c, body)
    validation = done["package"]["validation"]
    assert validation["passed"] is False
    assert any(i["check"] == "stage_failure" and "activity_generation" in i["message"]
               for i in validation["issues"])


# -- the API -----------------------------------------------------------------
def test_full_run_over_http(client, stem_doc):
    r = _read(client, stem_doc)
    assert r.status_code == 200
    body = r.json()
    assert body["document"]["filename"] == stem_doc.name
    planned = [s["id"] for s in body["steps"]]
    seen, done = _finish(client, body)
    assert planned[0] == seen[0] == "understand" and seen[-1] == "publish"
    assert set(seen) <= set(planned)
    assert set(done["files"]) == {"lesson_plan", "teacher_guide", "assessment_book"}
    assert all(v.startswith("JVBERi") for v in done["files"].values())   # "%PDF-"
    assert done["package"]["document"]["filename"] == stem_doc.name


def test_other_sites_are_refused(client, stem_doc):
    for origin in ("https://evil.example", "null", ""):
        r = client.post("/api/demo/read", headers={"Origin": origin},
                        files={"file": ("a.txt", b"x")})
        assert (r.status_code, r.json()["error"]["code"]) == (403, "cross_origin")
    for site, status in (("cross-site", 403), ("same-site", 403), ("same-origin", 415)):
        r = client.post("/api/demo/read", headers={"Sec-Fetch-Site": site},
                        files={"file": ("a.exe", b"x")})
        assert r.status_code == status


@pytest.mark.parametrize("name,data,status,code", [
    ("a.exe", b"x", 415, "unsupported_type"),
    ("a.pptx", b"x", 415, "unsupported_type"),
    ("a.txt", b"", 422, "empty"),
    ("a.pdf", b"not a pdf", 422, "unreadable"),
    ("a.docx", b"not a docx", 422, "unreadable"),
    ("a.txt", b"x" * (4 * 1024 * 1024 + 1), 413, "too_large"),
    ("a.txt", b"word " * 20001, 422, "unreadable"),
], ids=["exe", "pptx", "empty", "broken-pdf", "broken-docx", "over-4mb", "over-20000-words"])
def test_bad_uploads_get_a_clear_answer(client, name, data, status, code):
    r = client.post("/api/demo/read", files={"file": (name, data)})
    assert (r.status_code, r.json()["error"]["code"]) == (status, code)
    if len(data) == 5 * 20001:     # one figure for the length limit, the advertised one
        message = r.json()["error"]["message"]
        assert "about 7,000 words" in message and "20,000" not in message


def test_a_chapter_that_cannot_fit_the_quota_is_refused_before_spending(live):
    c = TestClient(index.app, headers=ORIGIN)
    text = "\n\n".join(f"# Section {i}\n" + f"Cells divide by mitosis in step {i}. " * 60
                       for i in range(45))
    r = c.post("/api/demo/read", files={"file": ("long.txt", text.encode())})
    assert (r.status_code, r.json()["error"]["code"]) == (422, "over_budget")
    assert FakeProvider.calls == 0


def test_the_advertised_length_fits_the_request_cap(client, live):
    words = client.get("/api/health").json()["limits"]["words"]
    assert words == 7_000
    sentence = "The chloroplast absorbs sunlight and converts carbon dioxide into glucose. "
    text = "\n\n".join(f"# Section {i}\n{sentence * 50}" for i in range(words // 500))
    r = client.post("/api/demo/read", files={"file": ("long.txt", text.encode())})
    assert r.status_code == 200, r.text


def test_edited_or_expired_runs_are_refused(client, stem_doc, monkeypatch):
    good = _read(client, stem_doc).json()["token"]
    body, _, signature = good.rpartition(".")
    for bad in ("", "x", f"{body[:-8]}AAAAAAA=.{signature}", f"{body}.{'0' * 64}", f"{body}.é"):
        r = client.post("/api/demo/step", json={"token": bad})
        assert (r.status_code, r.json()["error"]["code"]) == (400, "invalid_run")
    monkeypatch.setattr(token, "MAX_AGE_SECONDS", -1)
    assert client.post("/api/demo/step", json={"token": good}).status_code == 400


def test_daily_cap_counts_runs_not_uploads_or_retries(live, stem_doc, humanities_doc):
    c = TestClient(index.app, headers=ORIGIN)
    first, second = _read(c, stem_doc).json(), _read(c, humanities_doc).json()
    assert c.get("/api/health").json()["unavailable"] is None      # uploads are free
    for _ in range(g.ATTEMPTS_PER_STEP):
        assert c.post("/api/demo/step", json={"token": first["token"]}).status_code == 200
    r = c.post("/api/demo/step", json={"token": first["token"]})
    assert (r.status_code, r.json()["error"]["code"]) == (429, "too_many_attempts")
    r = c.post("/api/demo/step", json={"token": second["token"]})
    assert (r.status_code, r.json()["error"]["code"]) == (429, "daily_cap")
    assert int(r.headers["Retry-After"]) >= 60


def test_uploads_are_rate_limited_per_address(client, monkeypatch):
    monkeypatch.setattr(g, "UPLOADS_PER_HOUR", 2)
    send = lambda ip: client.post("/api/demo/read", headers={"X-Vercel-Forwarded-For": ip},
                                  files={"file": ("a.exe", b"x")}).status_code
    assert [send("1.1.1.1") for _ in range(3)] == [415, 415, 429]
    assert send("2.2.2.2") == 415


def test_x_forwarded_for_does_not_buy_a_new_budget(client, monkeypatch):
    monkeypatch.setattr(g, "UPLOADS_PER_HOUR", 2)
    codes = [client.post("/api/demo/read", headers={"X-Forwarded-For": f"10.0.0.{i}"},
                         files={"file": ("a.exe", b"x")}).status_code for i in range(3)]
    assert codes == [415, 415, 429]


def test_many_new_addresses_do_not_reset_a_limited_one(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(g, "_clock", lambda: clock[0])
    monkeypatch.setattr(g, "_MAX_KEYS", 3)
    guards = g.Guards()
    guards.check_rate("read", "idle", 5)                  # seen once, then quiet for an hour
    clock[0] = 3_700
    guards.check_rate("read", "abuser", 1)
    with pytest.raises(g.LimitHit):
        guards.check_rate("read", "abuser", 1)
    guards.check_rate("read", "a", 5)
    guards.check_rate("read", "b", 5)                     # full: the idle address goes
    assert ("read", "idle") not in guards._hits
    with pytest.raises(g.LimitHit):                       # and the limit still holds
        guards.check_rate("read", "abuser", 1)
    assert len(guards._hits) == 3                         # one forgotten, not all


def test_without_a_key_live_runs_are_off_not_faked(client, monkeypatch, stem_doc):
    monkeypatch.setattr(settings, "offline", False)
    monkeypatch.setattr(settings, "api_key", "")
    health = client.get("/api/health").json()
    assert health["mode"] == "off" and health["unavailable"]
    assert _read(client, stem_doc).status_code == 503


def test_responses_never_contain_the_key(live, stem_doc):
    c = TestClient(index.app, headers=ORIGIN)
    read = _read(c, stem_doc)
    FakeProvider.fail_on = lambda n: (401, {"error": {"message": "bad key test-key-not-real"}})
    failed = c.post("/api/demo/step", json={"token": read.json()["token"]})
    assert (failed.status_code, failed.json()["error"]["code"]) == (502, "step_failed")
    for r in (read, failed, c.get("/api/health")):
        assert settings.api_key not in r.text
    assert settings.api_key not in json.dumps(token.unseal(failed.json()["error"]["token"]))


def test_function_packages_use_the_same_pins_as_the_project():
    def pins(path):
        text = (ROOT / path).read_text(encoding="utf-8")
        return {m[1].lower().replace("_", "-"): m[2]
                for m in re.finditer(r"^([\w.-]+)==(\S+)", text, re.M)}

    project, function = pins("requirements.txt"), pins("api/requirements.txt")
    shared = project.keys() & function.keys()
    assert {"fastapi", "numpy", "pymupdf", "reportlab"} <= shared
    assert {n: function[n] for n in shared} == {n: project[n] for n in shared}
    assert not {"scikit-learn", "scipy"} & function.keys()


def _token_at(c, path, step):
    """Drive a run until ``step`` is next. Returns that step's token."""
    body = _read(c, path).json()
    while body["steps"][0]["id"] != step:
        body = c.post("/api/demo/step", json={"token": body["token"]}).json()
    return body["token"]


def test_a_run_in_progress_pauses_when_the_quota_is_used_up(live, stem_doc, monkeypatch):
    c = TestClient(index.app, headers=ORIGIN)
    t = _token_at(c, stem_doc, "plan")
    index.guards.mark_exhausted()
    spent = FakeProvider.calls
    r = c.post("/api/demo/step", json={"token": t})
    assert (r.status_code, r.json()["error"]["code"]) == (429, "quota_exhausted")
    assert r.json()["error"]["retry"] is True and int(r.headers["Retry-After"]) >= 60
    assert FakeProvider.calls == spent                     # refused before the model
    monkeypatch.setattr(index, "guards", g.Guards())       # the next day
    assert c.post("/api/demo/step", json={"token": t}).status_code == 200


def test_a_run_arriving_mid_way_counts_against_that_instance(live, stem_doc, humanities_doc,
                                                             monkeypatch):
    c = TestClient(index.app, headers=ORIGIN)
    t = _token_at(c, stem_doc, "plan")
    fresh = g.Guards()                                     # another instance, whose
    monkeypatch.setattr(index, "guards", fresh)            # one run today is someone else's
    assert c.post("/api/demo/step", json={"token": _read(c, humanities_doc).json()["token"]}
                  ).status_code == 200
    spent = FakeProvider.calls
    r = c.post("/api/demo/step", json={"token": t})
    assert (r.status_code, r.json()["error"]["code"]) == (429, "daily_cap")
    assert r.json()["error"]["retry"] is True and FakeProvider.calls == spent


def test_what_a_replayed_token_can_spend_on_one_instance(live, stem_doc, monkeypatch, tmp_path):
    """The residual, written down: one step's calls per instance, then the cache, then 429."""
    c = TestClient(index.app, headers=ORIGIN)
    t = _token_at(c, stem_doc, "assess")
    monkeypatch.setattr(index, "guards", g.Guards())       # a fresh instance:
    monkeypatch.setattr(settings, "cache_dir", tmp_path / "fresh-cache")  # empty cache too
    spent = []
    for _ in range(g.ATTEMPTS_PER_STEP):
        before = FakeProvider.calls
        assert c.post("/api/demo/step", json={"token": t}).status_code == 200
        spent.append(FakeProvider.calls - before)
    assert spent[0] > 0 and spent[1:] == [0] * (g.ATTEMPTS_PER_STEP - 1)
    r = c.post("/api/demo/step", json={"token": t})
    assert (r.status_code, r.json()["error"]["code"]) == (429, "too_many_attempts")


def test_health_answers_head_for_uptime_monitors(client):
    r = client.head("/api/health")
    assert r.status_code == 200 and r.headers["cache-control"] == "no-store"
