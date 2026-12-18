"""Stage 3 - Knowledge Extraction.

The most important stage in the system: everything downstream is generated
*from this object*, not from the raw document. That is deliberate.

  * It forces one clean grounding boundary: later stages work from one
    extracted, source-anchored object instead of re-reading the chapter.
  * It gives Stage 9 a reference corpus to score generated content against.
  * It keeps the per-period prompts small and cheap.

Long chapters are extracted section-group by section-group and merged, because
a single 30k-character prompt reliably loses items from the middle.
"""

from __future__ import annotations

import logging

from app.llm import get_llm
from app.llm.structured import generate_structured
from app.orchestrator.events import ProgressBus
from app.orchestrator.state import PipelineState
from app.prompts import ROLE_EXTRACTOR, system_for
from app.schemas.knowledge import KnowledgeBase

log = logging.getLogger("tkp.stage.03")

STAGE = "knowledge_extraction"
WINDOW_CHARS = 12000


def _windows(state: PipelineState) -> list[str]:
    chunks = state.retriever.chunks if state.retriever else []
    if not chunks:
        return [state.document.full_text[:WINDOW_CHARS]]  # type: ignore[union-attr]
    out, buf, size = [], [], 0
    for c in chunks:
        block = f"[{c.chunk_id}] section={c.section_title!r} page={c.page}\n{c.text}"
        if size + len(block) > WINDOW_CHARS and buf:
            out.append("\n\n".join(buf))
            buf, size = [], 0
        buf.append(block)
        size += len(block)
    if buf:
        out.append("\n\n".join(buf))
    return out


def _dedupe(kb: KnowledgeBase) -> KnowledgeBase:
    """Merge duplicates that appear when windows overlap on a concept."""

    def uniq(items, key):
        seen, out = set(), []
        for it in items:
            k = key(it).strip().lower()
            if not k or k in seen:
                continue
            seen.add(k)
            out.append(it)
        return out

    kb.concepts = uniq(kb.concepts, lambda c: c.name)
    kb.definitions = uniq(kb.definitions, lambda d: d.term)
    kb.formulae = uniq(kb.formulae, lambda f: f.name)
    kb.examples = uniq(kb.examples, lambda e: e.title)
    kb.misconceptions = uniq(kb.misconceptions, lambda m: m.statement)
    kb.learning_objectives = list(dict.fromkeys(kb.learning_objectives))
    kb.prerequisites = list(dict.fromkeys(kb.prerequisites))
    kb.keywords = list(dict.fromkeys(k.lower() for k in kb.keywords))
    kb.applications = list(dict.fromkeys(kb.applications))
    return kb


def _merge(parts: list[KnowledgeBase]) -> KnowledgeBase:
    merged = KnowledgeBase()
    for p in parts:
        merged.learning_objectives += p.learning_objectives
        merged.prerequisites += p.prerequisites
        merged.concepts += p.concepts
        merged.definitions += p.definitions
        merged.formulae += p.formulae
        merged.keywords += p.keywords
        merged.examples += p.examples
        merged.applications += p.applications
        merged.misconceptions += p.misconceptions
    return _dedupe(merged)


async def run(state: PipelineState, bus: ProgressBus) -> None:
    bus.start(STAGE, "Building the structured knowledge base")
    windows = _windows(state)
    llm = get_llm()
    system = system_for(ROLE_EXTRACTOR, state.classification)
    parts: list[KnowledgeBase] = []

    for i, window in enumerate(windows, start=1):
        scope = (
            "This is the ONLY portion of the chapter." if len(windows) == 1
            else f"This is portion {i} of {len(windows)} of the chapter. Extract only "
                 "what this portion supports; other portions are handled separately. "
                 "Do not repeat items you would expect in another portion."
        )
        user = f"""{scope}

{state.prefs.as_prompt_block()}

SOURCE CONTEXT:
{window}
"""
        kb = await generate_structured(
            llm, KnowledgeBase, system=system, user=user,
            tag=f"knowledge_extraction[{i}/{len(windows)}]", tier="strong",
        )
        parts.append(kb)
        bus.tick(i / len(windows), f"extracted portion {i}/{len(windows)}",
                 concepts=len(kb.concepts))

    kb = _merge(parts)

    # Record which chunks grounded the knowledge base, for the citation map.
    if state.retriever:
        _, cites = state.retriever.whole_document_context(max_chars=4000)
        state.cite("knowledge", cites)

    state.knowledge = kb
    log.info("knowledge base: %d concepts, %d definitions, %d formulae, "
             "%d misconceptions", len(kb.concepts), len(kb.definitions),
             len(kb.formulae), len(kb.misconceptions))
    bus.end(STAGE, f"{len(kb.concepts)} concepts, {len(kb.definitions)} definitions, "
                   f"{len(kb.formulae)} formulae",
            concepts=len(kb.concepts), objectives=len(kb.learning_objectives))
