"""Deterministic consistency and completeness checks.

These are the cheap, certain checks - the ones that should never need an LLM.
Schema conformance is already guaranteed upstream by ``generate_structured``,
so everything here is about *cross-artifact coherence*, which is where a
multi-stage generative pipeline actually breaks.
"""

from __future__ import annotations

from app.orchestrator.state import PipelineState
from app.schemas.package import ValidationReport


def run_rule_checks(state: PipelineState, report: ValidationReport) -> None:
    kb = state.knowledge
    plan = state.plan

    # ---- completeness ------------------------------------------------
    if not kb or not any(o.strip() for o in kb.learning_objectives):
        report.add("objectives_present", "error",
                   "No learning objectives were extracted.")
    if not kb or not kb.concepts:
        report.add("concepts_present", "error", "No concepts were extracted.")
    if kb and not kb.misconceptions:
        report.add("misconceptions_present", "warning",
                   "No misconceptions extracted; gap analysis will be weaker.")

    if not plan or not plan.periods:
        report.add("plan_present", "error", "Teaching plan has no periods.")
        return

    # ---- coverage: every core concept must be taught somewhere -------
    assert kb is not None
    core = [c.name for c in kb.concepts if c.depth == "core"]
    scheduled = {c.lower() for p in plan.periods for c in p.concepts_covered}
    uncovered = [c for c in core if c.lower() not in scheduled]
    coverage = 1.0 - (len(uncovered) / len(core)) if core else 1.0
    report.coverage["core_concepts"] = round(coverage, 4)
    if uncovered:
        report.add("concept_coverage", "warning",
                   f"{len(uncovered)} core concept(s) not scheduled in any period: "
                   f"{', '.join(uncovered[:5])}")

    objectives = {o.lower().strip() for o in kb.learning_objectives if o.strip()}
    planned_obj = {o.lower().strip() for p in plan.periods for o in p.objectives if o.strip()}
    if objectives:
        hit = sum(1 for o in objectives
                  if any(o[:40] in po or po[:40] in o for po in planned_obj))
        report.coverage["objectives"] = round(hit / len(objectives), 4)
        if hit / len(objectives) < 0.6:
            report.add("objective_coverage", "warning",
                       f"Only {hit}/{len(objectives)} learning objectives are "
                       "reflected in the period plan.")

    # ---- consistency across periods ----------------------------------
    numbers = [p.period_number for p in plan.periods]
    if numbers != list(range(1, len(numbers) + 1)):
        report.add("period_numbering", "error",
                   f"Period numbers are not contiguous from 1: {numbers}")

    content_nums = {c.period_number for c in state.classroom_content}
    missing_content = sorted(set(numbers) - content_nums)
    if missing_content:
        report.add("content_completeness", "error",
                   f"No classroom content generated for period(s): {missing_content}")
    report.coverage["periods_with_content"] = round(
        len(content_nums) / max(1, len(numbers)), 4
    )

    for c in state.classroom_content:
        loc = f"period_{c.period_number}"
        if not c.teacher_script.strip():
            report.add("teacher_script", "error", "Empty teacher script.", loc)
        if not c.blackboard_notes:
            report.add("blackboard_notes", "warning", "No blackboard notes.", loc)
        if not c.exit_ticket.strip():
            report.add("exit_ticket", "warning", "Missing exit ticket.", loc)
        if not c.checkpoint_questions:
            report.add("checkpoints", "warning",
                       "No checkpoint questions - no in-period comprehension check.", loc)

    # ---- activities ---------------------------------------------------
    act_periods = {a.period_number for a in state.activities.activities}
    if missing_act := sorted(set(numbers) - act_periods):
        report.add("activity_coverage", "warning",
                   f"No activity designed for period(s): {missing_act}")
    kinds = {a.kind for a in state.activities.activities}
    if len(state.activities.activities) >= 3 and len(kinds) < 2:
        report.add("activity_variety", "warning",
                   f"All activities use the same format ({kinds}); vary them.")
    for a in state.activities.activities:
        period = next((p for p in plan.periods if p.period_number == a.period_number), None)
        if period and a.duration_minutes > period.duration_minutes:
            report.add("activity_timing", "error",
                       f"Activity {a.activity_id} ({a.duration_minutes} min) exceeds "
                       f"period {period.period_number} ({period.duration_minutes} min).",
                       a.activity_id)

    # ---- assessment ----------------------------------------------------
    a = state.assessment
    if not a.items:
        report.add("assessment_present", "error", "No graded assessment items.")
    else:
        total = sum(i.marks for i in a.items)
        if total != a.total_marks:
            report.add("marks_total", "error",
                       f"total_marks={a.total_marks} but items sum to {total}.")
        for item in a.items:
            if not item.question.strip() or item.marks <= 0:
                report.add("graded_item", "error",
                           "Graded items need a question and positive marks.", item.item_id)
            key = item.answer_key.strip().upper().rstrip(".)")
            if (item.item_type == "mcq" and len(key) == 1 and "A" <= key <= "Z"
                    and ord(key) - ord("A") >= len(item.options)
                    and key not in {option.strip().upper() for option in item.options}):
                report.add("answer_key", "error",
                           "MCQ key refers to a missing option.", item.item_id)
            if item.item_type == "mcq" and len(item.options) < 3:
                report.add("mcq_options", "error",
                           f"MCQ {item.item_id} has {len(item.options)} options.",
                           item.item_id)
            if item.item_type == "numerical" and not item.solution_steps:
                report.add("numerical_solution", "warning",
                           f"Numerical item {item.item_id} has no solution steps.",
                           item.item_id)
            if item.item_type == "long_answer" and not item.rubric:
                report.add("rubric_present", "warning",
                           f"Long-answer item {item.item_id} has no rubric.",
                           item.item_id)
            if not item.answer_key.strip():
                report.add("answer_key", "error",
                           f"Item {item.item_id} has no answer key.", item.item_id)

        tested = {c.lower() for i in a.items for c in i.concepts_tested}
        untested = [c for c in core if c.lower() not in tested]
        report.coverage["concepts_assessed"] = round(
            1 - len(untested) / len(core), 4) if core else 1.0
        if untested:
            report.add("assessment_coverage", "warning",
                       f"{len(untested)} core concept(s) never assessed: "
                       f"{', '.join(untested[:5])}")

    # ---- gap analysis ---------------------------------------------------
    if not state.gaps.gaps:
        report.add("gap_analysis", "warning", "No learning gaps identified.")
    for g in state.gaps.gaps:
        if not g.diagnostic_question.strip():
            report.add("diagnostic_question", "warning",
                       f"Gap {g.gap_id} has no diagnostic question.", g.gap_id)
        if not g.remedial_action.strip():
            report.add("remedial_action", "warning",
                       f"Gap {g.gap_id} has no remedial action.", g.gap_id)
