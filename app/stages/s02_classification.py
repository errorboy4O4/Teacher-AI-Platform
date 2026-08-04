"""Stage 2 - Educational Classification.

Runs on a sample of the document rather than the whole thing: the opening,
a middle slice and the exercises are enough to place a chapter, and it keeps
this cheap stage cheap. The result gates every later prompt (via the domain
lens), so a wrong call here is expensive - hence the explicit confidence field
and the teacher override.
"""

from __future__ import annotations

import logging

from app.llm import get_llm
from app.llm.structured import generate_structured
from app.orchestrator.events import ProgressBus
from app.orchestrator.state import PipelineState
from app.prompts import ROLE_CLASSIFIER, system_for
from app.schemas.knowledge import Classification

log = logging.getLogger("tkp.stage.02")

STAGE = "classification"


def _sample(state: PipelineState, budget: int = 2500) -> str:
    doc = state.document
    assert doc is not None
    chunks = state.retriever.chunks if state.retriever else []
    if not chunks:
        return doc.full_text[:budget]
    head = chunks[: max(2, len(chunks) // 4)]
    mid = chunks[len(chunks) // 2 : len(chunks) // 2 + 2]
    tail = chunks[-2:]
    picked, seen = [], set()
    for c in head + mid + tail:
        if c.chunk_id in seen:
            continue
        seen.add(c.chunk_id)
        picked.append(f"[{c.chunk_id}] {c.section_title}\n{c.text}")
    return "\n\n".join(picked)[:budget]


async def run(state: PipelineState, bus: ProgressBus) -> None:
    bus.start(STAGE, "Placing the document in a curriculum")
    doc = state.document
    assert doc is not None

    user = f"""Classify this educational document.

DOCUMENT SIGNALS (from the parser, use as evidence):
- filename: {doc.metadata.filename}
- detected content profile: {doc.metadata.detected_profile}
- pages: {doc.metadata.page_count}, words: {doc.metadata.word_count}
- equation density: {doc.metadata.equation_density} (0 = prose, >0.1 = maths-heavy)
- section headings: {[s.title for s in doc.sections][:25]}
- contains tables: {bool(doc.tables)}, contains figures: {bool(doc.figures)}

{state.prefs.as_prompt_block()}

SOURCE CONTEXT:
{_sample(state, budget=3000)}

Set domain_type to 'stem' for science/maths/technology, 'humanities' for
history/civics/geography/economics, 'language' for language or literature, and
'mixed' only when the chapter genuinely spans both modes.
"""

    llm = get_llm()
    classification = await generate_structured(
        llm, Classification,
        system=system_for(ROLE_CLASSIFIER),
        user=user, tag="classification", temperature=0.1,
    )

    if state.prefs.grade_override:
        log.info("grade overridden by teacher: %s -> %s",
                 classification.grade, state.prefs.grade_override)
        classification.grade = state.prefs.grade_override
        classification.grade_confidence = 1.0
    if state.prefs.language and state.prefs.language != "en":
        classification.language = state.prefs.language

    state.classification = classification
    bus.end(STAGE, f"{classification.subject} / {classification.grade} / "
                   f"{classification.topic} [{classification.domain_type}]",
            subject=classification.subject, grade=classification.grade,
            domain=classification.domain_type,
            confidence=classification.grade_confidence)
