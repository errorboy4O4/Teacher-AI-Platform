"""Regression checks for partial failures, source limits and concurrent uploads."""

import asyncio
import json
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from app import api
from app.demo import ledger
from app.llm.structured import extract_json
from app.orchestrator.events import ProgressBus
from app.orchestrator.graph import _run_stage
from app.orchestrator.state import PipelineState
from app.parsing.router import parse_document
from app.rag.chunker import _split_words, chunk_document
from app.rag.retriever import Retriever


def test_failed_validation_cannot_pass():
    state = PipelineState()
    failure = AsyncMock(side_effect=RuntimeError("private detail"))
    asyncio.run(_run_stage("validation", failure, False, state, ProgressBus(state.run_id)))
    assert not state.validation.passed
    assert "private detail" not in state.validation.model_dump_json()


def test_contention_with_failed_lookup_never_authorizes_spend():
    store = AsyncMock()
    store.claim.return_value = False
    store.get.side_effect = ledger.StoreError("offline")
    claim = asyncio.run(ledger.begin(store, "run", "plan", token_age=10))
    assert claim.outcome == "unavailable"


def test_store_uses_complete_configuration(monkeypatch):
    monkeypatch.setenv("UPSTASH_REDIS_REST_URL", "https://unpaired.invalid")
    monkeypatch.delenv("UPSTASH_REDIS_REST_TOKEN", raising=False)
    monkeypatch.setenv("KV_REST_API_URL", "https://paired.invalid")
    monkeypatch.setenv("KV_REST_API_TOKEN", "sample")
    assert ledger.from_env().url == "https://paired.invalid"


def test_embedded_fence_keeps_outer_object():
    lesson = {"script": 'Try ```json {"x": 1}``` in class'}
    assert extract_json(json.dumps(lesson)) == lesson
    assert extract_json(json.dumps(json.dumps(lesson))) == lesson


def test_last_chunk_never_repeats_its_own_tail():
    words = list(map(str, range(370)))
    assert _split_words(" ".join(words), 220, 40)[-1].split() == words[180:]


def test_zero_overlap_is_respected(stem_doc):
    doc = parse_document(stem_doc)
    doc.sections[0].text = " ".join(map(str, range(125)))
    chunks = chunk_document(doc, target_words=60, overlap_words=0)
    assert chunks[1].text.split("\n", 1)[1].split()[0] == "60"


def test_context_and_citations_fit_budget(stem_doc):
    retriever = Retriever(parse_document(stem_doc))
    for limit in [0, 20, 200, 500, 9000]:
        text, cites = retriever.context_block("respiration", max_chars=limit)
        assert len(text) <= limit
        assert all(c.chunk_id in text and c.quote in " ".join(text.split()) for c in cites)
    assert [c.chunk_id for c in retriever.source_citations()] == [
        c.chunk_id for c in retriever.chunks
    ]


@pytest.fixture
def one_slot(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "MAX_RUNS", 1)
    monkeypatch.setattr(api, "RUNS", {})
    monkeypatch.setattr(api, "UPLOAD_DIR", tmp_path)
    return tmp_path


class Incoming:
    filename = "chapter.txt"

    def __init__(self, data=b"chapter"):
        self.data = data

    async def read(self, size):
        await asyncio.sleep(0)
        block, self.data = self.data[:size], self.data[size:]
        return block


def test_concurrent_uploads_keep_registry_bounded(one_slot):
    async def send():
        await asyncio.gather(api.upload(Incoming()), api.upload(Incoming()))

    asyncio.run(send())
    assert len(api.RUNS) == len(list(one_slot.iterdir())) == 1


def test_rejected_upload_preserves_run_and_stream(one_slot, monkeypatch):
    rid = asyncio.run(api.upload(Incoming()))["run_id"]
    bus = api.RUNS[rid]["bus"]
    with monkeypatch.context() as m:
        m.setattr(api.settings, "max_upload_mb", 0)
        with pytest.raises(HTTPException) as failure:
            asyncio.run(api.upload(Incoming()))
    assert failure.value.status_code == 413
    assert rid in api.RUNS and not bus.closed
    asyncio.run(api.upload(Incoming()))
    assert bus.closed and len(list(one_slot.iterdir())) == 1


def test_cancelled_upload_cleans_partial_file(one_slot):
    upload = Incoming()
    upload.read = AsyncMock(side_effect=[b"partial", asyncio.CancelledError()])
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(api.upload(upload))
    assert not list(one_slot.iterdir())
