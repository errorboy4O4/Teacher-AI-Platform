"""Stage 7 - Assessment Generation.

Split into two concurrent calls - the graded paper and the formative checks -
because they have genuinely different design constraints and merging them into
one prompt reliably produced a paper with quiz-grade items in it.
"""

from __future__ import annotations

import logging

from app.llm import get_llm
from app.llm.structured import generate_structured
from app.orchestrator.events import ProgressBus
from app.orchestrator.state import PipelineState
from app.prompts import ROLE_ASSESSMENT, system_for
from app.schemas.teaching import Assessment

log = logging.getLogger("tkp.stage.07")

STAGE = "assessment_generation"


def _shared_block(state: PipelineState) -> str:
    kb = state.knowledge
    plan = state.plan
    assert kb is not None and plan is not None
    core_concepts = [c.name for c in kb.concepts if c.depth == "core"]
    return f"""
LEARNING OBJECTIVES (the paper must cover these):
{chr(10).join('- ' + o for o in kb.learning_objectives) or '- (none)'}

CORE CONCEPTS THAT MUST BE ASSESSED:
{chr(10).join(f'- {name}' for name in core_concepts) or '- (none)'}

CONCEPTS TAUGHT:
{chr(10).join(f'- [{c.depth}] {c.name}' for c in kb.concepts[:24]) or '- (none)'}

FORMULAE AVAILABLE FOR NUMERICAL ITEMS:
{chr(10).join(f'- {f.name}: {f.expression}' for f in kb.formulae) or '- (none - avoid numerical items)'}

MISCONCEPTIONS (use these to build diagnostic MCQ distractors):
{chr(10).join(f'- {m.statement}' for m in kb.misconceptions) or '- (none)'}

PERIOD SEQUENCE (for scope):
{chr(10).join(f'- P{p.period_number}: {p.title}' for p in plan.periods)}

{state.prefs.as_prompt_block()}
""".strip()


async def _summative(state: PipelineState, context: str) -> Assessment:
    plan = state.plan
    assert plan is not None
    user = f"""Build the END-OF-CHAPTER GRADED PAPER.

{_shared_block(state)}

SOURCE CONTEXT:
{context or '(none)'}

Requirements:
- Create exactly 8 graded items.
- Use a compact mixture of MCQ, short_answer, long_answer, and numerical
  items only when the source contains suitable formulae.
- Keep every question and answer concise.
- Do not include explanations outside the JSON object.
- Every core concept must appear in at least one item's concepts_tested list.
- Use the exact concept names supplied above in concepts_tested.
- Every item must have a non-empty answer_key.
- Leave formative_items empty; they are generated separately.
- Return exactly one compact JSON object with no Markdown or trailing commas.
"""
    return await generate_structured(
        get_llm(), Assessment,
        system=system_for(ROLE_ASSESSMENT, state.classification),
        user=user, tag="assessment_summative", tier="strong",
    )


async def _formative(state: PipelineState, context: str) -> Assessment:
    plan = state.plan
    assert plan is not None
    user = f"""Build the FORMATIVE IN-CLASS CHECKS - not a graded paper.

{_shared_block(state)}

SOURCE CONTEXT:
{context or '(none)'}

Requirements:
- 2 quick checks per period ({len(plan.periods)} periods -> about {2 * len(plan.periods)} items),
  each answerable in under 90 seconds, usable as a hands-up or one-line answer.
- Put them ALL in formative_items and leave items EMPTY.
- Each must map to the concepts of its period; note the period in the rubric
  field as e.g. 'Period 2 check'.
- Use item_id values 'f01', 'f02', ...
"""
    return await generate_structured(
        get_llm(), Assessment,
        system=system_for(ROLE_ASSESSMENT, state.classification),
        user=user, tag="assessment_formative",
    )


async def run(state: PipelineState, bus: ProgressBus) -> None:
    bus.start(STAGE, "Writing assessments and answer keys")

    context = ""
    if state.retriever and state.knowledge:
        context, cites = state.retriever.context_block(
            " ".join(state.knowledge.concept_names[:6]) or "chapter summary",
            top_k=3,
            max_chars=4500,
        )
        state.cite("assessment", cites)

    llm = get_llm()
    summative, formative = await llm.gather(
        [_summative(state, context), _formative(state, context)]
    )

    assessment = Assessment()
    if isinstance(summative, Exception):
        message = f"summative assessment failed ({summative.__class__.__name__})"
        state.errors.append(message)
        log.error(message)
        assessment = Assessment(
            title="Assessment generation failed",
            items=[],
            formative_items=[],
            total_marks=0,
        )
    else:
        assessment = summative
    bus.tick(0.6, "graded paper ready")

    if isinstance(formative, Exception):
        state.errors.append(f"formative assessment failed ({formative.__class__.__name__})")
        log.error("formative assessment failed: %s", formative)
    else:
        assessment.formative_items = formative.formative_items or formative.items

    # The model is not trusted to add up; marks are recomputed here.
    computed = sum(i.marks for i in assessment.items)
    if computed and computed != assessment.total_marks:
        log.info("correcting total_marks %s -> %s", assessment.total_marks, computed)
        assessment.total_marks = computed

    state.assessment = assessment
    bus.end(STAGE, f"{len(assessment.items)} graded items ({assessment.total_marks} marks) "
                   f"+ {len(assessment.formative_items)} formative checks",
            items=len(assessment.items), marks=assessment.total_marks,
            formative=len(assessment.formative_items))
