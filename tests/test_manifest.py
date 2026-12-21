"""The run manifest is the receipt people quote, so it must not be able to lie:
the JSON on disk carries the final totals, the cost covers this run only, and a
USD figure never appears without a price someone actually supplied."""

import asyncio
import json
from pathlib import Path

from app.config import Settings, settings
from app.llm import get_llm
from app.llm.client import LLMUsage
from app.orchestrator.graph import run_pipeline

DOC = Path(__file__).resolve().parent / "fixtures" / "stem_life_processes.txt"


def test_package_on_disk_records_final_totals():
    state = asyncio.run(run_pipeline(str(DOC)))
    run = json.loads(Path(state.artifacts["package_json"]).read_text(encoding="utf-8"))["run"]
    assert run["total_seconds"] == state.manifest.total_seconds > 0
    assert run["stage_timings"][-1]["stage"] == "publishing"


def test_cost_is_not_computed_without_a_known_price():
    usage = LLMUsage(prompt_tokens=1_000_000, completion_tokens=1_000_000)
    unpriced = Settings(price_in_per_m=None, price_out_per_m=None)
    assert usage.cost(unpriced) is None
    assert usage.cost(Settings(price_in_per_m=0.5, price_out_per_m=None)) is None
    assert usage.cost(Settings(price_in_per_m=0.5, price_out_per_m=3.0)) == 3.5


def test_cost_covers_this_run_not_the_whole_process(monkeypatch):
    """The LLM client is a process-wide singleton; a second run used to be
    billed for the first one's tokens as well."""
    monkeypatch.setattr(settings, "price_in_per_m", 1.0)
    monkeypatch.setattr(settings, "price_out_per_m", 1.0)
    monkeypatch.setattr(get_llm().usage, "prompt_tokens", 5_000_000)   # earlier run
    state = asyncio.run(run_pipeline(str(DOC)))
    assert state.manifest.estimated_cost_usd == 0.0


def test_manifest_names_the_models_that_answered(monkeypatch):
    """Configured model and answering model differ when a fallback kicks in."""
    import app.orchestrator.graph as graph

    real_stage = graph.s02.run

    async def stage_answered_by_backup(state, bus):
        get_llm().usage.by_model["backup"] += 1
        await real_stage(state, bus)

    monkeypatch.setattr(graph, "PIPELINE", [
        (n, stage_answered_by_backup if n == "classification" else f, c)
        for n, f, c in graph.PIPELINE])
    monkeypatch.setenv("TKP_ORCHESTRATOR", "sequential")
    state = asyncio.run(run_pipeline(str(DOC)))
    run = json.loads(Path(state.artifacts["package_json"]).read_text(encoding="utf-8"))["run"]
    assert run["models_used"] == {"backup": 1} and run["model"] == "backup"


def test_readme_states_the_real_number_of_rule_checks():
    import re
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    rules = set(re.findall(r'report\.add\(\s*"(\w+)"', (root / "app/validation/rules.py").read_text()))
    assert f"{len(rules)} deterministic" in (root / "README.md").read_text(encoding="utf-8")
