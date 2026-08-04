"""Stage 1 - Document Intelligence + indexing."""

from __future__ import annotations

import logging

from app.orchestrator.events import ProgressBus
from app.orchestrator.state import PipelineState
from app.parsing import parse_document
from app.rag.retriever import Retriever

log = logging.getLogger("tkp.stage.01")

STAGE = "document_intelligence"


async def run(state: PipelineState, bus: ProgressBus) -> None:
    bus.start(STAGE, "Parsing document and preserving structure")

    doc = parse_document(state.source_path, declared_profile=state.declared_profile)
    state.document = doc
    bus.tick(0.7, "structure extracted",
             sections=len(doc.sections), tables=len(doc.tables),
             figures=len(doc.figures), profile=doc.metadata.detected_profile)

    log.info(
        "parsed %s: %d sections, %d tables, %d figures, %d words, parser=%s",
        doc.metadata.filename, len(doc.sections), len(doc.tables),
        len(doc.figures), doc.metadata.word_count, doc.metadata.parser_used,
    )
    bus.end(STAGE, f"{len(doc.sections)} sections, {len(doc.tables)} tables "
                   f"({doc.metadata.parser_used})")

    # ---- indexing is its own progress stage: on a long chapter the local
    # embedder fit is a visible pause and the user deserves to see why.
    bus.start("indexing", "Building retrieval index over the source document")
    retriever = Retriever(doc)
    state.retriever = retriever
    state.manifest.embedding_backend = retriever.backend
    bus.end("indexing", f"{len(retriever.chunks)} chunks indexed ({retriever.backend})",
            chunks=len(retriever.chunks))
