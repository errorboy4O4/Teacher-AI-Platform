"""Stage 5 - Classroom Content Generation.

One LLM call per period, fanned out concurrently under the client's semaphore.
Rationale (this is a deliberate architecture answer, not an accident):

  * a failure is isolated to one period instead of poisoning the whole lesson set
  * each prompt stays small, so quality per period is higher than one mega-call
  * wall-clock time is bounded by the slowest period, not their sum
  * retries are per-period and cheap

Each period retrieves its own source context by querying the index with that
period's concepts, so a period about the Calvin cycle sees the Calvin cycle
passages - not the whole chapter.
"""

from __future__ import annotations

import logging

from app.llm import get_llm
from app.llm.structured import generate_structured
from app.orchestrator.events import ProgressBus
from app.orchestrator.state import PipelineState
from app.prompts import ROLE_CONTENT, system_for
from app.schemas.teaching import Period, PeriodContent

log = logging.getLogger("tkp.stage.05")

STAGE = "content_generation"


def _period_query(period: Period) -> str:
    return " ".join([period.title, *period.concepts_covered, *period.objectives])


async def _one_period(state: PipelineState, period: Period) -> tuple[int, PeriodContent, list]:
    kb = state.knowledge
    assert kb is not None
    llm = get_llm()

    context, cites = ("", [])
    if state.retriever:
        context, cites = state.retriever.context_block(_period_query(period), top_k=6)

    relevant_concepts = [
        c for c in kb.concepts
        if c.name in period.concepts_covered
        or any(c.name.lower() in cc.lower() for cc in period.concepts_covered)
    ] or kb.concepts[:4]

    defs = [d for d in kb.definitions
            if any(d.term.lower() in c.name.lower() or c.name.lower() in d.term.lower()
                   for c in relevant_concepts)] or kb.definitions[:4]

    user = f"""Write the complete classroom materials for this single period.

PERIOD {period.period_number} OF {state.plan.period_count if state.plan else '?'}
- Title: {period.title}
- Duration: {period.duration_minutes} minutes
- Bloom focus: {period.bloom_focus}
- Pedagogical strategy chosen by the planner: {period.pedagogical_strategy}
- Objectives for this period:
{chr(10).join('  - ' + o for o in period.objectives) or '  - (derive from concepts)'}

CONCEPTS TO TEACH IN THIS PERIOD:
{chr(10).join(f'- {c.name}: {c.explanation}' for c in relevant_concepts)}

DEFINITIONS AVAILABLE:
{chr(10).join(f'- {d.term}: {d.definition}' for d in defs) or '- (none)'}

FORMULAE AVAILABLE:
{chr(10).join(f'- {f.name}: {f.expression}' for f in kb.formulae) or '- (none)'}

MISCONCEPTIONS TO ADDRESS WHILE TEACHING:
{chr(10).join(f'- {m.statement} -> {m.correction}' for m in kb.misconceptions[:6]) or '- (none)'}

{state.prefs.as_prompt_block()}

SOURCE CONTEXT (the chapter passages for this period):
{context or '(index unavailable - rely on the knowledge base above)'}

Budget the teacher script to fit {period.duration_minutes} minutes, leaving room
for the entry ticket, the activity slot, checkpoint questions and the exit ticket.
Set period_number to {period.period_number}.
"""

    content = await generate_structured(
        llm, PeriodContent,
        system=system_for(ROLE_CONTENT, state.classification),
        user=user, tag=f"content[p{period.period_number}]", tier="strong",
    )
    content.period_number = period.period_number
    return period.period_number, content, cites


async def run(state: PipelineState, bus: ProgressBus,
              only: set[int] | None = None) -> None:
    """``only`` limits the stage to some period numbers, so a host with a request
    time limit can spread it over several calls; results add up on the state."""
    plan = state.plan
    assert plan is not None
    bus.start(STAGE, f"Generating materials for {plan.period_count} periods")

    llm = get_llm()
    periods = [p for p in plan.periods if only is None or p.period_number in only]
    results = await llm.gather([_one_period(state, p) for p in periods])

    contents: list[PeriodContent] = list(state.classroom_content)
    for period, res in zip(periods, results):
        if isinstance(res, Exception):
            msg = f"period {period.period_number} content generation failed ({res.__class__.__name__})"
            log.error(msg)
            state.errors.append(msg)
            bus.log(msg)
            continue
        number, content, cites = res
        contents.append(content)
        state.cite(f"period_{number}_content", cites)
        bus.tick(len(contents) / max(1, plan.period_count),
                 f"period {number} materials ready")

    if periods and all(isinstance(result, Exception) for result in results):
        raise RuntimeError("No lessons generated for the requested periods.")
    contents.sort(key=lambda c: c.period_number)
    state.classroom_content = contents
    bus.end(STAGE, f"{len(contents)}/{plan.period_count} periods generated",
            generated=len(contents), failed=plan.period_count - len(contents))
