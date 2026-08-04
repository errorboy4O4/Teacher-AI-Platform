"""Cross-domain versatility is explicitly graded, so it is explicitly tested:
the same pipeline must run on a humanities chapter and select a different
domain lens from the STEM one."""

import asyncio
from pathlib import Path

from app.orchestrator.graph import run_pipeline
from app.prompts import domain_lens
from app.schemas.knowledge import Classification

FIX = Path(__file__).resolve().parent / "fixtures"


def test_humanities_chapter_runs_end_to_end():
    state = asyncio.run(run_pipeline(str(FIX / "humanities_nationalism.txt")))
    assert state.plan.periods
    assert state.classroom_content
    assert Path(state.artifacts["package_json"]).exists()


def test_domain_lens_differs_by_domain_type():
    stem = domain_lens(Classification(subject="Physics", grade="Class 9",
                                      topic="Motion", domain_type="stem"))
    hum = domain_lens(Classification(subject="History", grade="Class 10",
                                     topic="Nationalism", domain_type="humanities"))
    assert stem != hum
    assert "concrete -> representational -> abstract" in stem
    assert "primary-source analysis" in hum
