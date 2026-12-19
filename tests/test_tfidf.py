"""The NumPy TF-IDF used on Vercel must give scikit-learn's numbers."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from app.orchestrator.events import ProgressBus
from app.orchestrator.state import PipelineState
from app.parsing import parse_document
from app.rag.embedder import LocalTfidfEmbedder
from app.rag.retriever import Retriever
from app.rag.tfidf import STOP_WORDS, WordCharTfidf
from app.schemas.package import TeacherKnowledgePackage, ValidationReport
from app.stages.s09_validation import run as validate

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = {"science_life_processes": "stem_life_processes.txt",
           "history_nationalism_europe": "humanities_nationalism.txt"}
ODD = ["", "a", "a I", "Être naïve — façade", "x  y\tz\n\nlong   gaps", "H2O + CO2 -> C6H12O6",
       "the and of", "no not never", "पौधे प्रकाश", "state-of-the-art e.g. 3.14", "aaa aaa aaa"]


@pytest.fixture
def no_sklearn(monkeypatch):
    for name in ("sklearn.feature_extraction.text", "sklearn.pipeline"):
        monkeypatch.setitem(sys.modules, name, None)       # makes the import fail


def _texts(sample):
    p = json.loads((ROOT / "samples" / f"{sample}.json").read_text(encoding="utf-8"))
    lessons = p["classroom_content"]
    return ([c["teacher_script"] for c in lessons] + [c["exit_ticket"] for c in lessons]
            + [i["question"] for i in p["assessment"]["items"]]
            + [f["claim"] for f in p["validation"]["flagged_claims"]])


@pytest.mark.parametrize("sample", SAMPLES)
def test_vectors_match_scikit_learn(sample):
    doc = parse_document(ROOT / "tests" / "fixtures" / SAMPLES[sample])
    corpus = [c.text for c in Retriever(doc).chunks]
    reference, port = LocalTfidfEmbedder(), WordCharTfidf(char_weight=0.25)
    expected_fit = reference._vec.fit_transform(corpus).toarray()
    assert np.allclose(port.fit_transform(corpus), expected_fit, rtol=0, atol=1e-12)
    texts = _texts(sample) + ODD
    expected = reference._vec.transform(texts).toarray()
    assert np.allclose(port.transform(texts), expected, rtol=0, atol=1e-12)


def test_stop_words_match_scikit_learn():
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    assert STOP_WORDS == ENGLISH_STOP_WORDS


def test_a_long_document_works_without_scikit_learn(no_sklearn, monkeypatch):
    monkeypatch.setitem(sys.modules, "sklearn.decomposition", None)
    e = LocalTfidfEmbedder()
    e.fit([f"section {i} about plants and light" for i in range(250)])
    assert e.name == "local:tfidf" and e.encode(["plants and light"]).shape[0] == 1


@pytest.mark.parametrize("sample", SAMPLES)
def test_both_real_samples_get_the_same_verdict_without_scikit_learn(sample, no_sklearn):
    """Re-validate the committed live runs with the port: every score must come out equal."""
    import asyncio

    p = TeacherKnowledgePackage.model_validate_json(
        (ROOT / "samples" / f"{sample}.json").read_text(encoding="utf-8"))
    doc = parse_document(ROOT / "tests" / "fixtures" / SAMPLES[sample])
    state = PipelineState(
        document=doc, retriever=Retriever(doc), classification=p.classification,
        knowledge=p.knowledge, plan=p.teaching_plan, classroom_content=p.classroom_content,
        activities=p.activities, assessment=p.assessment, gaps=p.gap_analysis,
        validation=ValidationReport())
    assert isinstance(state.retriever.embedder._vec, WordCharTfidf)
    asyncio.run(validate(state, ProgressBus("t")))
    now, then = state.validation, p.validation
    assert (now.passed, now.topical_grounding_score) == (then.passed, then.topical_grounding_score)
    assert now.flagged_claims == then.flagged_claims
    assert now.coverage["claims_checked"] == then.coverage["claims_checked"]
