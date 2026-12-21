"""Caps that protect the owner's API key on a public demo. Both must trip before
any LLM call is made."""

import asyncio
import io

import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.limits import UploadTooLarge, check_upload_size
from app.llm import get_llm
from app.orchestrator.graph import run_pipeline
from app.parsing.router import UnsupportedDocument, parse_document


def test_size_cap_message_names_the_limit_and_the_fix(monkeypatch):
    monkeypatch.setattr(settings, "max_upload_mb", 1)
    check_upload_size(1024 * 1024)                       # exactly at the cap is fine
    with pytest.raises(UploadTooLarge, match=r"2\.0 MB.*limit is 1 MB.*single chapter"):
        check_upload_size(2 * 1024 * 1024)


def test_api_rejects_oversized_upload_and_keeps_nothing(monkeypatch, tmp_path):
    import app.api as api

    monkeypatch.setattr(settings, "max_upload_mb", 1)
    monkeypatch.setattr(api, "UPLOAD_DIR", tmp_path)
    big = io.BytesIO(b"x" * (2 * 1024 * 1024))
    r = TestClient(api.app, client=("127.0.0.1", 50000)).post("/api/upload", files={"file": ("big.txt", big)})
    assert r.status_code == 413
    assert "the limit is 1 MB" in r.json()["detail"]
    assert list(tmp_path.iterdir()) == []


def test_word_cap_stops_the_run_before_any_llm_call(monkeypatch, stem_doc):
    monkeypatch.setattr(settings, "max_document_words", 50)
    with pytest.raises(UnsupportedDocument, match=r"limit is 50 words"):
        parse_document(stem_doc)
    before = get_llm().usage.calls
    with pytest.raises(Exception, match=r"limit is 50 words"):
        asyncio.run(run_pipeline(str(stem_doc)))
    assert get_llm().usage.calls == before


def test_zero_disables_the_word_cap(monkeypatch, stem_doc):
    monkeypatch.setattr(settings, "max_document_words", 0)
    assert parse_document(stem_doc).sections
