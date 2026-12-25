"""Retrieval + citation minting.

Everything generated downstream is grounded through this class, and every
retrieval returns both the context string that goes into the prompt and the
``Citation`` objects that go into the package. Because they are produced from
the same call, the citations in the TKP are guaranteed to be the chunks the
model actually saw - not a post-hoc reconstruction.
"""

from __future__ import annotations

from app.config import settings
from app.rag.chunker import Chunk, chunk_document
from app.rag.embedder import get_embedder
from app.rag.store import ScoredChunk, VectorStore
from app.schemas.document import ParsedDocument
from app.schemas.package import Citation


class Retriever:
    def __init__(self, doc: ParsedDocument) -> None:
        self.doc = doc
        self.chunks: list[Chunk] = chunk_document(doc)
        self.embedder = get_embedder()
        self.store = VectorStore(self.embedder)
        self.store.add(self.chunks)

    # ------------------------------------------------------------------
    @property
    def backend(self) -> str:
        return self.embedder.name

    def retrieve(self, query: str, top_k: int | None = None) -> list[ScoredChunk]:
        return self.store.search(query, top_k or settings.retrieval_top_k)

    def context_block(
        self, query: str, top_k: int | None = None, max_chars: int = 9000
    ) -> tuple[str, list[Citation]]:
        """Return (prompt-ready context, citations) for a query."""
        hits = self.retrieve(query, top_k)
        parts: list[str] = []
        cites: list[Citation] = []
        used = 0
        for i, h in enumerate(hits, start=1):
            c = h.chunk
            header = f"[{c.chunk_id}] section={c.section_title!r} page={c.page}"
            body = c.text.strip()
            block = f"{header}\n{body}"
            remaining = max_chars - used - (2 if parts else 0)
            if remaining <= len(header) + 1:
                break
            if len(block) > remaining:
                if parts:
                    break
                body = body[:remaining - len(header) - 1]
                block = f"{header}\n{body}"
            used += len(block) + (2 if parts else 0)
            parts.append(block)
            cites.append(
                Citation(
                    citation_id=f"cite{i:02d}",
                    chunk_id=c.chunk_id,
                    section_id=c.section_id,
                    section_title=c.section_title,
                    page=c.page,
                    quote=" ".join(body.split())[:240],
                    relevance=round(h.score, 4),
                )
            )
        return "\n\n".join(parts), cites

    def source_citations(self) -> list[Citation]:
        """Stage 3 consumes every chunk across its extraction windows."""
        return [
            Citation(citation_id=f"cite{i:02d}", chunk_id=c.chunk_id,
                     section_id=c.section_id, section_title=c.section_title,
                     page=c.page, quote=c.snippet(160), relevance=1.0)
            for i, c in enumerate(self.chunks, start=1)
        ]

    def whole_document_context(self, max_chars: int = 24000) -> tuple[str, list[Citation]]:
        """Ordered full-text view, used by the classification/extraction stages
        where the model needs the whole chapter rather than a focused slice."""
        parts: list[str] = []
        cites: list[Citation] = []
        used = 0
        for i, c in enumerate(self.chunks, start=1):
            block = f"[{c.chunk_id}] section={c.section_title!r} page={c.page}\n{c.text.strip()}"
            used += 2 if parts else 0
            if used + len(block) > max_chars:
                break
            used += len(block)
            parts.append(block)
            cites.append(
                Citation(
                    citation_id=f"cite{i:02d}", chunk_id=c.chunk_id,
                    section_id=c.section_id, section_title=c.section_title,
                    page=c.page, quote=c.snippet(160), relevance=1.0,
                )
            )
        truncated = used < sum(len(c.text) for c in self.chunks)
        if truncated:
            parts.append("[... document truncated to fit the context budget ...]")
        return "\n\n".join(parts), cites
