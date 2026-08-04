"""Stage 6 - Activity Generation.

A separate agent from Stage 5 on purpose. Activity design is a different skill
from scripting a lecture, and separating them means the content prompt is not
competing with the activity prompt for the model's attention. It also lets the
activity agent see the whole sequence at once, which is how it avoids
generating five variations of "discuss in groups".
"""

from __future__ import annotations

import logging

from app.llm import get_llm
from app.llm.structured import generate_structured
from app.orchestrator.events import ProgressBus
from app.orchestrator.state import PipelineState
from app.prompts import ROLE_ACTIVITY, system_for
from app.schemas.teaching import ActivitySet

log = logging.getLogger("tkp.stage.06")

STAGE = "activity_generation"


async def run(state: PipelineState, bus: ProgressBus) -> None:
    plan = state.plan
    kb = state.knowledge
    assert plan is not None and kb is not None
    bus.start(STAGE, "Designing classroom activities")

    period_block = "\n".join(
        f"- Period {p.period_number} ({p.duration_minutes} min, bloom={p.bloom_focus}): "
        f"{p.title} | concepts: {', '.join(p.concepts_covered) or 'n/a'}"
        for p in plan.periods
    )

    context = ""
    if state.retriever:
        query = " ".join([kb.concept_names and " ".join(kb.concept_names[:8]) or "",
                          " ".join(kb.applications[:5])])
        context, cites = state.retriever.context_block(query or plan.periods[0].title, top_k=5)
        state.cite("activities", cites)

    user = f"""Design one activity for EVERY period below, plus at most two extra
activities if a period clearly warrants a second.

PERIOD SEQUENCE:
{period_block}

REAL-WORLD APPLICATIONS MENTIONED IN THE CHAPTER (good activity seeds):
{chr(10).join('- ' + a for a in kb.applications) or '- (none stated)'}

WORKED EXAMPLES IN THE CHAPTER:
{chr(10).join('- ' + e.title for e in kb.examples) or '- (none)'}

{state.prefs.as_prompt_block()}
Classroom resource level: {state.prefs.resource_level}

SOURCE CONTEXT:
{context or '(none)'}

Vary the `kind` across the sequence - repeated formats lose the class. Each
activity's duration must fit inside its period alongside teaching time.
Use activity_id values of the form 'a01', 'a02', ...
"""

    llm = get_llm()
    activity_set = await generate_structured(
        llm, ActivitySet,
        system=system_for(ROLE_ACTIVITY, state.classification),
        user=user, tag="activities", tier="strong",
    )

    valid_periods = {p.period_number for p in plan.periods}
    kept = []
    for i, a in enumerate(activity_set.activities, start=1):
        a.activity_id = f"a{i:02d}"
        if a.period_number not in valid_periods:
            a.period_number = plan.periods[min(i - 1, len(plan.periods) - 1)].period_number
        limit = next(p.duration_minutes for p in plan.periods if p.period_number == a.period_number)
        if a.duration_minutes > limit:
            log.warning("activity %s longer than its period (%d>%d); clamping",
                        a.activity_id, a.duration_minutes, limit)
            a.duration_minutes = max(5, int(limit * 0.5))
        kept.append(a)
    activity_set.activities = kept
    state.activities = activity_set

    # Link each period's content back to its activity.
    by_period = {a.period_number: a.activity_id for a in kept}
    for content in state.classroom_content:
        content.classroom_activity_ref = by_period.get(content.period_number)

    kinds = sorted({a.kind for a in kept})
    bus.end(STAGE, f"{len(kept)} activities across {len(kinds)} formats",
            count=len(kept), kinds=kinds)
