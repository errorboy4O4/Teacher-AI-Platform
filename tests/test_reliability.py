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


def test_object_wrapped_in_a_list_is_accepted():
    assert extract_json('[{"title": "Lesson"}]') == {"title": "Lesson"}
    with pytest.raises(ValueError):
        extract_json('[{"title": "One"}, {"title": "Two"}]')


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
        ordered, sources = retriever.whole_document_context(max_chars=limit)
        assert len(ordered) <= limit and all(c.chunk_id in ordered for c in sources)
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


def test_small_chunks_do_not_lose_words():
    words = list(map(str, range(20)))
    chunks = _split_words(" ".join(words), 4, 0)
    assert " ".join(chunks).split() == words


def test_ordered_sources_skip_index_until_first_search(stem_doc):
    retriever = Retriever(parse_document(stem_doc), defer_index=True)
    assert retriever.source_citations()
    assert retriever._store is None
    assert retriever.retrieve("respiration")
    index = retriever.store
    assert retriever.retrieve("nutrition")
    assert retriever.store is index


def test_gateway_period_bounds_match_published_schema():
    from pydantic import ValidationError

    for value in (14, 121):
        with pytest.raises(ValidationError):
            api.StartRequest(period_length_minutes=value)
    for value in (15, 120):
        assert api.StartRequest(period_length_minutes=value).period_length_minutes == value


def test_invalid_mcq_and_blank_objective_are_not_credited():
    from app.schemas.knowledge import KnowledgeBase
    from app.schemas.teaching import AssessmentItem, Period, TeachingPlan
    from app.validation.rules import run_rule_checks

    state = PipelineState()
    state.knowledge = KnowledgeBase(learning_objectives=["Compare the two processes"])
    state.plan = TeachingPlan(period_count=1, default_period_minutes=40, periods=[
        Period(period_number=1, duration_minutes=40, title="Lesson", objectives=[" "])])
    state.assessment.items = [AssessmentItem(
        item_id="q1", question=" ", marks=-3, item_type="mcq",
        options=["one", "two", "three"], answer_key="D")]
    state.assessment.total_marks = -3
    run_rule_checks(state, state.validation)
    assert state.validation.coverage["objectives"] == 0
    errors = {i.check for i in state.validation.issues if i.severity == "error"}
    assert {"graded_item", "answer_key"} <= errors


def test_embedding_outage_after_corpus_uses_local_scoring(stem_doc, monkeypatch):
    from unittest.mock import Mock

    from app.schemas.knowledge import KnowledgeBase
    from app.schemas.teaching import AssessmentItem
    from app.stages import s09_validation

    state = PipelineState()
    state.knowledge = KnowledgeBase()
    state.retriever = Retriever(parse_document(stem_doc))
    state.retriever.embedder = Mock()
    state.retriever.embedder.encode.side_effect = [object(), RuntimeError("provider down")]
    state.assessment.items = [AssessmentItem(
        item_id="q1", question="What is respiration?", item_type="short_answer",
        answer_key="The process of respiration releases energy from food in cells.")]
    monkeypatch.setattr(s09_validation, "run_rule_checks", lambda *_: None)
    asyncio.run(s09_validation.run(state, ProgressBus(state.run_id)))
    assert state.retriever.embedder.encode.call_count == 2
    assert state.validation.coverage["claims_checked"] >= 1
    assert any("local TF-IDF" in i.message for i in state.validation.issues)
