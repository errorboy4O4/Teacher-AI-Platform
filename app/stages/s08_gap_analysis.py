"""Stage 8 - Learning Gap Analysis.

Seeded from the Stage 3 misconceptions so the gaps stay tied to the chapter,
then deepened: severity, formation cause, a discriminating diagnostic question,
observable signs, and a costed remedial action.
"""

from __future__ import annotations

import logging

from app.llm import get_llm
from app.llm.structured import generate_structured
from app.orchestrator.events import ProgressBus
from app.orchestrator.state import PipelineState
from app.prompts import ROLE_GAP, system_for
from app.schemas.teaching import GapAnalysis

log = logging.getLogger("tkp.stage.08")

STAGE = "gap_analysis"


async def run(state: PipelineState, bus: ProgressBus) -> None:
    kb = state.knowledge
    assert kb is not None
    bus.start(STAGE, "Predicting learning gaps and remediation")

    context = ""
    if state.retriever:
        seed = " ".join(m.statement for m in kb.misconceptions[:6]) or \
               " ".join(kb.concept_names[:8])
        context, cites = state.retriever.context_block(seed, top_k=5)
        state.cite("gap_analysis", cites)

    user = f"""Produce the learning gap analysis for this chapter.

MISCONCEPTIONS ALREADY IDENTIFIED DURING EXTRACTION (expand and deepen these first):
{chr(10).join(f'- {m.statement} -> correction: {m.correction}' for m in kb.misconceptions) or '- (none extracted)'}

PREREQUISITES THE CHAPTER ASSUMES (a gap here blocks everything downstream):
{chr(10).join('- ' + p for p in kb.prerequisites) or '- (none)'}

CORE CONCEPTS:
{chr(10).join(f'- {c.name}: {c.explanation[:150]}' for c in kb.concepts if c.depth == 'core') or '- (none)'}

{state.prefs.as_prompt_block()}

SOURCE CONTEXT:
{context or '(none)'}

Return between 4 and 8 gaps, ordered by severity (high first). Use gap_id
values 'g01', 'g02', ... Also list prerequisite_risks: prior knowledge whose
absence would derail this chapter.
"""

    gaps = await generate_structured(
        get_llm(), GapAnalysis,
        system=system_for(ROLE_GAP, state.classification),
        user=user, tag="gap_analysis", tier="strong",
    )

    order = {"high": 0, "medium": 1, "low": 2}
    gaps.gaps.sort(key=lambda g: order.get(g.severity, 3))
    for i, g in enumerate(gaps.gaps, start=1):
        g.gap_id = f"g{i:02d}"
    state.gaps = gaps

    high = sum(1 for g in gaps.gaps if g.severity == "high")
    bus.end(STAGE, f"{len(gaps.gaps)} gaps identified ({high} high severity)",
            gaps=len(gaps.gaps), high_severity=high)
