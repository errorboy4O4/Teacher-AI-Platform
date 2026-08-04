"""End-to-end pipeline behaviour, offline.

These run against the deterministic mock provider, so they assert on
*structure, wiring and invariants* - not on content quality, which needs a
real model and human judgement.
"""

import asyncio
import json
from pathlib import Path

import pytest

from app.orchestrator.events import STAGE_ORDER, ProgressBus
from app.orchestrator.graph import SequentialRunner, get_runner, run_pipeline
from app.orchestrator.state import TeachingPreferences
from app.schemas.package import TeacherKnowledgePackage


@pytest.fixture(scope="module")
def result(request):
    doc = Path(__file__).resolve().parent / "fixtures" / "stem_life_processes.txt"
    return asyncio.run(run_pipeline(str(doc),
                                    prefs=TeachingPreferences(period_length_minutes=40)))


def test_all_ten_stages_produce_output(result):
    assert result.document and result.document.sections
    assert result.classification.subject
    assert result.knowledge.concepts
    assert result.plan.periods
    assert result.classroom_content
    assert result.activities.activities
    assert result.assessment.items
    assert result.gaps.gaps
    assert result.validation is not None
    assert Path(result.artifacts["package_json"]).exists()


def test_package_round_trips_through_its_schema(result):
    blob = json.loads(Path(result.artifacts["package_json"]).read_text())
    restored = TeacherKnowledgePackage.model_validate(blob)
    assert restored.teaching_plan.period_count == result.plan.period_count


def test_teacher_period_length_constraint_is_honoured(result):
    assert all(p.duration_minutes == 40 for p in result.plan.periods)


def test_content_exists_for_every_planned_period(result):
    planned = {p.period_number for p in result.plan.periods}
    generated = {c.period_number for c in result.classroom_content}
    assert planned == generated


def test_activities_fit_inside_their_period(result):
    limits = {p.period_number: p.duration_minutes for p in result.plan.periods}
    for a in result.activities.activities:
        assert a.duration_minutes <= limits[a.period_number]


def test_assessment_marks_add_up(result):
    assert result.assessment.total_marks == sum(i.marks for i in result.assessment.items)


def test_manifest_records_every_stage_with_timing(result):
    stages = {t.stage for t in result.manifest.stage_timings}
    expected = set(STAGE_ORDER) - {"indexing"}   # indexing is folded into stage 1
    assert expected.issubset(stages)
    assert result.manifest.total_seconds > 0


def test_pdfs_are_rendered(result):
    pdfs = result.artifacts.get("pdfs", {})
    assert set(pdfs) == {"lesson_plan", "teacher_guide", "assessment_book"}
    for path in pdfs.values():
        assert Path(path).stat().st_size > 1000


def test_progress_is_monotonic_and_reaches_100():
    doc = Path(__file__).resolve().parent / "fixtures" / "stem_life_processes.txt"
    bus = ProgressBus("test")
    asyncio.run(run_pipeline(str(doc), bus=bus))
    values = [e.progress for e in bus.history]
    assert values == sorted(values), "progress went backwards"
    assert values[-1] == 100
    assert bus.history[-1].kind == "done"


def test_both_runners_are_available_and_agree_on_shape():
    runner = get_runner()
    assert runner.name in {"langgraph", "sequential"}
    assert "document_intelligence" in runner.diagram()
    assert "publishing" in SequentialRunner().diagram()


def test_subject_slug_is_filesystem_safe():
    """Regression: subjects like 'Social Science / History' turned the auto
    filename into a nested path and crashed the CLI writer."""
    from app.cli import _slug

    assert _slug("Social Science / History") == "social_science_history"
    assert _slug("Physics & Chemistry") == "physics_chemistry"
    assert _slug("../../etc/passwd") == "etc_passwd"
    assert _slug("") == "package"
    assert "/" not in _slug("[mock] subject: nation / europe")
