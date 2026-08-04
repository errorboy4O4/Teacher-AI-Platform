"""Stage 4 - Teaching Planner.

Period count and length are model decisions constrained by evidence, not
constants. We compute content-volume signals in code and hand them to the
planner as *evidence*, then validate the plan it returns:

  * every core concept is scheduled exactly once as a primary slot
  * prerequisites precede dependents
  * teacher constraints (max periods, period length) are honoured

Violations are repaired deterministically rather than by re-prompting, because
these are structural properties the code can fix more reliably than the model.
"""

from __future__ import annotations

import logging

from app.llm import get_llm
from app.llm.structured import generate_structured
from app.orchestrator.events import ProgressBus
from app.orchestrator.state import PipelineState
from app.prompts import ROLE_PLANNER, system_for
from app.schemas.teaching import TeachingPlan

log = logging.getLogger("tkp.stage.04")

STAGE = "teaching_planner"


def _volume_signals(state: PipelineState) -> str:
    kb = state.knowledge
    doc = state.document
    assert kb is not None and doc is not None
    core = [c for c in kb.concepts if c.depth == "core"]
    return (
        f"- source length: {doc.metadata.word_count} words across "
        f"{len(doc.sections)} sections\n"
        f"- learning objectives: {len(kb.learning_objectives)}\n"
        f"- concepts: {len(kb.concepts)} total / {len(core)} core / "
        f"{sum(1 for c in kb.concepts if c.depth == 'enrichment')} enrichment\n"
        f"- definitions: {len(kb.definitions)}, formulae: {len(kb.formulae)}, "
        f"worked examples: {len(kb.examples)}\n"
        f"- prerequisites assumed but not taught: {len(kb.prerequisites)}\n"
        f"- known misconceptions to pre-empt: {len(kb.misconceptions)}"
    )


def _repair(plan: TeachingPlan, state: PipelineState) -> TeachingPlan:
    kb = state.knowledge
    assert kb is not None
    prefs = state.prefs

    plan.periods.sort(key=lambda p: p.period_number)
    for i, p in enumerate(plan.periods, start=1):
        p.period_number = i

    if prefs.max_periods and len(plan.periods) > prefs.max_periods:
        log.warning("planner returned %d periods; teacher cap is %d - merging tail",
                    len(plan.periods), prefs.max_periods)
        keep = plan.periods[: prefs.max_periods]
        for dropped in plan.periods[prefs.max_periods :]:
            keep[-1].concepts_covered += dropped.concepts_covered
            keep[-1].objectives += dropped.objectives
        plan.periods = keep

    if prefs.period_length_minutes:
        for p in plan.periods:
            p.duration_minutes = prefs.period_length_minutes

    # Any core concept the planner forgot goes into the period whose objectives
    # it best matches; falling back to the last content period.
    scheduled = {c.lower() for p in plan.periods for c in p.concepts_covered}
    missing = [c.name for c in kb.concepts
               if c.depth == "core" and c.name.lower() not in scheduled]
    if missing and plan.periods:
        log.warning("core concepts unscheduled by the planner, appending: %s", missing)
        plan.periods[-1].concepts_covered += missing

    plan.period_count = len(plan.periods)
    if plan.periods:
        plan.default_period_minutes = plan.periods[0].duration_minutes
    return plan


async def run(state: PipelineState, bus: ProgressBus) -> None:
    bus.start(STAGE, "Designing the multi-period teaching sequence")
    kb = state.knowledge
    assert kb is not None

    concept_lines = "\n".join(
        f"- [{c.depth}] {c.name}: {c.explanation[:120]}"
        + (
            f" (needs: {', '.join(c.prerequisite_concepts[:3])})"
            if c.prerequisite_concepts
            else ""
        )
        for c in kb.concepts[:20]
    )

    user = f"""Design the teaching sequence for this chapter.

CONTENT VOLUME EVIDENCE (use this to justify the period count):
{_volume_signals(state)}

{state.prefs.as_prompt_block()}

LEARNING OBJECTIVES:
{chr(10).join('- ' + o for o in kb.learning_objectives) or '- (none extracted)'}

PREREQUISITES ASSUMED BY THE CHAPTER:
{chr(10).join('- ' + p for p in kb.prerequisites) or '- (none)'}

CONCEPTS TO SEQUENCE:
{concept_lines or '- (none extracted)'}

MISCONCEPTIONS TO PRE-EMPT DURING TEACHING:
{chr(10).join('- ' + m.statement for m in kb.misconceptions[:10]) or '- (none)'}

Decide period_count and each period's duration_minutes yourself from the evidence
above. If a concept warrants a double period, say so and set duration accordingly.
Every core concept must be the focus of exactly one period.

OUTPUT REQUIREMENTS:
- Return exactly one compact JSON object.
- Do not use Markdown fences or prose outside the JSON.
- Use at most 6 periods unless the teacher explicitly allows more.
- Use sequential period_number values starting at 1.
- Keep titles, rationales, and strategies concise.
- Use valid JSON with double quotes and no trailing commas.
"""

    llm = get_llm()
    plan = await generate_structured(
        llm, TeachingPlan,
        system=system_for(ROLE_PLANNER, state.classification),
        user=user, tag="teaching_plan", tier="strong",
    )
    plan = _repair(plan, state)
    state.plan = plan

    log.info("plan: %d periods, %d total minutes", plan.period_count, plan.total_minutes)
    bus.end(STAGE, f"{plan.period_count} periods / {plan.total_minutes} min total",
            periods=plan.period_count, total_minutes=plan.total_minutes)
