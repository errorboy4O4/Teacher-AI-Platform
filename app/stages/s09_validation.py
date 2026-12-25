"""Stage 9 - Validation."""

from __future__ import annotations

import logging

from app.config import settings
from app.orchestrator.events import ProgressBus
from app.orchestrator.state import PipelineState
from app.validation.topical_grounding import Claim, TopicalGroundingChecker, segment_claims
from app.validation.rules import run_rule_checks

log = logging.getLogger("tkp.stage.09")

STAGE = "validation"


def _collect_claims(state: PipelineState) -> list[Claim]:
    """Gather generated prose that makes subject-matter assertions."""
    claims: list[Claim] = []

    for c in state.classroom_content:
        loc = f"period_{c.period_number}"
        claims += segment_claims(c.teacher_script, f"{loc}.teacher_script")
        claims += segment_claims(" ".join(c.blackboard_notes), f"{loc}.blackboard_notes")
        claims += segment_claims(c.entry_ticket, f"{loc}.entry_ticket")
        claims += segment_claims(c.mentor_moment, f"{loc}.mentor_moment")
        for q in c.checkpoint_questions:
            claims += segment_claims(q.expected_answer, f"{loc}.checkpoint_answer")

    for item in state.assessment.items:
        claims += segment_claims(item.question, f"assessment.{item.item_id}.question")
        claims += segment_claims(item.answer_key, f"assessment.{item.item_id}.answer")
        if item.solution_steps:
            claims += segment_claims(item.solution_steps,
                                     f"assessment.{item.item_id}.solution")

    for g in state.gaps.gaps:
        claims += segment_claims(g.diagnostic_answer, f"gap.{g.gap_id}.answer")
        claims += segment_claims(g.remedial_action, f"gap.{g.gap_id}.remedy")

    for a in state.activities.activities:
        claims += segment_claims(a.student_task, f"activity.{a.activity_id}.task")

    return claims


async def run(state: PipelineState, bus: ProgressBus) -> None:
    bus.start(STAGE, "Validating schema, coverage and topical grounding")
    report = state.validation
    report.schema_valid = True   # guaranteed by generate_structured upstream

    run_rule_checks(state, report)
    bus.tick(0.35, f"{len(report.issues)} rule findings")

    if state.retriever and state.knowledge:
        corpus = [c.text for c in state.retriever.chunks] + \
                 state.knowledge.grounding_corpus()
        embedder = state.retriever.embedder
        claims = _collect_claims(state)
        bus.tick(0.55, f"scoring {len(claims)} generated statements")

        try:
            checker = TopicalGroundingChecker(embedder, corpus)
            result = checker.check(claims)
        except Exception as exc:  # noqa: BLE001
            # API embedder exhausted (429) or down - degrade to local TF-IDF so
            # the run still completes with a grounding signal instead of dying.
            log.warning("API embedder failed (%s); falling back to local TF-IDF", exc)
            from app.rag.embedder import LocalTfidfEmbedder
            report.add("topical_grounding", "warning",
                       "API embedder unavailable; scored with the local TF-IDF "
                       "embedder instead (lexical, weaker on paraphrase).")
            checker = TopicalGroundingChecker(LocalTfidfEmbedder(), corpus)
            result = checker.check(claims)
        report.topical_grounding_score = round(result.score, 4)
        report.coverage["claims_checked"] = float(result.checked)
        report.coverage["claims_exempted_as_pedagogy"] = float(result.exempted)
        report.coverage["claims_below_threshold"] = float(len(result.flagged))
        report.flagged_claims = [
            {
                "location": c.location,
                "claim": c.text[:400],
                "similarity": round(c.score, 4),
                "nearest_source": c.nearest,
            }
            # cap the report size; they are ordered worst-first
            for c in sorted(result.flagged, key=lambda x: x.score)[:40]
        ]

        threshold = settings.topical_grounding_threshold
        if result.checked:
            flagged_ratio = len(result.flagged) / result.checked
            if flagged_ratio > 0.25:
                report.add(
                    "topical_grounding", "error",
                    f"{len(result.flagged)}/{result.checked} subject-matter statements "
                    f"({flagged_ratio:.0%}) fall below the topical grounding threshold "
                    f"({threshold}). Review flagged_claims before classroom use.",
                )
            elif result.flagged:
                report.add(
                    "topical_grounding", "warning",
                    f"{len(result.flagged)}/{result.checked} statements have low "
                    f"topical similarity to the source. Listed in flagged_claims.",
                )
        for loc, score in sorted(result.per_location.items(), key=lambda kv: kv[1])[:3]:
            if score < threshold:
                report.add("topical_grounding_location", "warning",
                           f"Lowest topical similarity: {loc} (mean {score:.2f}).", loc)
    else:
        report.add("topical_grounding", "warning",
                   "Retriever unavailable; topical grounding check skipped.")

    for err in state.errors:
        report.add("stage_failure", "error", err)

    bus.end(STAGE,
            f"{'PASS' if report.passed else 'FAIL'} - topical grounding "
            f"{report.topical_grounding_score:.2f}, {report.error_count} errors, "
            f"{report.warning_count} warnings",
            passed=report.passed, topical_grounding=report.topical_grounding_score,
            errors=report.error_count, warnings=report.warning_count)
