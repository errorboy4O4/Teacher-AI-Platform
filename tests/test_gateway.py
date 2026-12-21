"""The FastAPI gateway, run in mock mode: access, run lifecycle, progress stream, leaks."""

import asyncio
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.api as api
from app.config import settings
from app.orchestrator.events import ProgressBus

ROOT = Path(__file__).resolve().parents[1]
CHAPTER = (ROOT / "tests/fixtures/stem_life_processes.txt").read_bytes()
TOKEN = "test-gateway-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture
def gw(monkeypatch, tmp_path):
    for name, value in {"offline": True, "output_dir": tmp_path / "out",
                        "cache_dir": tmp_path / "cache", "embedding_backend": "local"}.items():
        monkeypatch.setattr(settings, name, value)
    monkeypatch.setattr(api, "UPLOAD_DIR", tmp_path / "up")
    (tmp_path / "up").mkdir()
    monkeypatch.setenv("TKP_GATEWAY_TOKEN", TOKEN)
    api.RUNS.clear()
    yield TestClient(api.app, headers=AUTH), tmp_path
    api.RUNS.clear()


def _run(c, data=CHAPTER, name="chapter.txt", **prefs):
    run_id = c.post("/api/upload", files={"file": (name, data)}).json()["run_id"]
    assert c.post(f"/api/runs/{run_id}/start", json=prefs).status_code == 200
    return run_id, c.get(f"/api/runs/{run_id}").json()      # background task has run


def _events(c, run_id):
    with c.stream("GET", f"/api/runs/{run_id}/events") as r:
        return [json.loads(line[5:]) for line in r.iter_lines() if line.startswith("data:")]


# -- access ----------------------------------------------------------------------
def test_without_a_token_only_this_machine_is_answered(monkeypatch):
    monkeypatch.delenv("TKP_GATEWAY_TOKEN", raising=False)
    remote = TestClient(api.app, client=("203.0.113.9", 5000))
    assert remote.get("/api/health").status_code == 200           # load balancers
    assert remote.head("/api/health").status_code == 200
    r = remote.post("/api/upload", files={"file": ("a.txt", b"x")})
    assert r.status_code == 403 and "TKP_GATEWAY_TOKEN" in r.json()["detail"]
    assert remote.get("/docs").status_code == 403
    local = TestClient(api.app, client=("127.0.0.1", 5000))
    assert local.get("/api/runs/nope").status_code == 404           # through to the route


@pytest.mark.usefixtures("gw")
def test_with_a_token_every_caller_must_send_it():
    remote = TestClient(api.app, client=("203.0.113.9", 5000))
    assert remote.get("/api/runs/nope").status_code == 401
    assert remote.get("/api/runs/nope", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert remote.get("/api/runs/nope", headers=AUTH).status_code == 404


def test_other_sites_are_not_allowed_by_cors(gw):
    c, _ = gw
    ask = lambda origin: c.options("/api/upload", headers={
        "Origin": origin, "Access-Control-Request-Method": "POST"}).headers
    assert "access-control-allow-origin" not in ask("https://evil.example")
    assert ask("http://localhost:5173")["access-control-allow-origin"] == "http://localhost:5173"


# -- run lifecycle -----------------------------------------------------------------
def test_a_run_completes_and_cannot_be_started_again(gw):
    c, tmp = gw
    run_id, status = _run(c)
    assert status["status"] == "complete" and status["error"] is None
    assert not any((tmp / "up").iterdir())                          # upload removed once read
    r = c.post(f"/api/runs/{run_id}/start", json={})
    assert r.status_code == 409 and "already complete" in r.json()["detail"]
    assert c.get(f"/api/runs/{run_id}/files/lesson_plan").status_code == 200


@pytest.mark.parametrize("prefs", [
    {"max_periods": -5}, {"max_periods": 0}, {"max_periods": 500},
    {"period_length_minutes": 100000}, {"period_length_minutes": 1},
    {"class_size": -1}, {"resource_level": "lavish"}, {"declared_profile": "../etc"},
    {"focus_note": "x" * 1001},
])
def test_start_options_out_of_range_are_refused(gw, prefs):
    c, _ = gw
    run_id = c.post("/api/upload", files={"file": ("a.txt", CHAPTER)}).json()["run_id"]
    assert c.post(f"/api/runs/{run_id}/start", json=prefs).status_code == 422
    assert c.get(f"/api/runs/{run_id}").json()["status"] == "uploaded"


def test_runs_kept_in_memory_and_on_disk_are_bounded(gw, monkeypatch):
    c, tmp = gw
    monkeypatch.setattr(api, "MAX_RUNS", 2)
    first, _ = _run(c)
    first_out = tmp / "out" / first
    assert first_out.exists()
    _run(c)
    _run(c)
    assert len(api.RUNS) == 2 and first not in api.RUNS and not first_out.exists()
    for entry in api.RUNS.values():                                 # all busy: refuse
        entry["status"] = "running"
    assert c.post("/api/upload", files={"file": ("a.txt", CHAPTER)}).status_code == 503


# -- progress stream ---------------------------------------------------------------
def test_late_subscribers_each_get_the_whole_run_and_an_end(gw):
    c, _ = gw
    run_id, _ = _run(c)
    first, second = _events(c, run_id), _events(c, run_id)
    assert first == second and len(first) > 10
    assert [e["kind"] for e in first].count("done") == 1
    assert first[-1]["kind"] == "close"


def test_live_subscribers_do_not_split_the_events():
    async def go():
        bus = ProgressBus("t")
        seen = {"a": [], "b": []}

        async def read(name):
            async for ev in bus.stream():
                seen[name].append(ev.message)

        readers = [asyncio.create_task(read(n)) for n in seen]
        await asyncio.sleep(0)
        bus.start("classification", "one")
        bus.log("two")
        bus.done("three")
        await asyncio.wait_for(asyncio.gather(*readers), 1)
        return seen

    seen = asyncio.run(go())
    assert seen["a"] == seen["b"] == ["one", "two", "three"]


# -- what errors may say -----------------------------------------------------------
def test_a_failed_run_does_not_reveal_server_paths(gw):
    c, tmp = gw
    run_id, status = _run(c, data=b"not a pdf", name="broken.pdf")
    assert status["status"] == "failed"
    shown = json.dumps(status) + json.dumps(_events(c, run_id))
    assert "document_intelligence" in status["error"]               # still says where
    for leak in (str(tmp), "uploads", "\\\\", ":/", "C:"):
        assert leak not in shown, leak


def test_progress_events_of_a_good_run_carry_no_paths(gw):
    c, tmp = gw
    run_id, _ = _run(c)
    shown = json.dumps(_events(c, run_id))
    assert str(tmp) not in shown and str(tmp).replace("\\", "\\\\") not in shown
