"""RAG: chunk-to-section anchoring and retrieval relevance."""

from app.parsing import parse_document
from app.rag.retriever import Retriever


def test_every_chunk_anchors_to_a_real_section(stem_doc):
    doc = parse_document(stem_doc)
    r = Retriever(doc)
    valid = {s.section_id for s in doc.sections}
    assert r.chunks
    for c in r.chunks:
        assert c.section_id in valid, "a chunk lost its citation anchor"


def test_retrieval_finds_the_right_section(stem_doc):
    doc = parse_document(stem_doc)
    r = Retriever(doc)
    hits = r.retrieve("how do plants transport water from roots to leaves", top_k=3)
    titles = " ".join(h.chunk.section_title or "" for h in hits).lower()
    assert "transportation" in titles


def test_citations_are_minted_from_retrieved_chunks(stem_doc):
    doc = parse_document(stem_doc)
    r = Retriever(doc)
    ctx, cites = r.context_block("anaerobic respiration in yeast", top_k=3)
    assert cites and len(cites) <= 3
    for c in cites:
        assert c.chunk_id in ctx      # the citation is a chunk the model saw
        assert c.quote
