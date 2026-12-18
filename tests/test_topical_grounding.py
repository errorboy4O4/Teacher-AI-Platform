"""The topical grounding check must actually discriminate. This is the test that
matters: a fabricated claim has to score below a claim taken from the source,
and teaching instructions must be exempted rather than flagged.

It must also be honest about what it cannot do: see the KNOWN LIMITATION tests
at the bottom, which pin down the wrong statements it lets through."""

import pytest

from app.config import Settings, startup_warnings
from app.rag.embedder import LocalTfidfEmbedder
from app.schemas.package import ValidationReport
from app.validation.topical_grounding import TopicalGroundingChecker, segment_claims

SOURCE = [
    "Photosynthesis uses carbon dioxide and water in the presence of sunlight "
    "and chlorophyll to produce glucose and oxygen.",
    "Stomata are tiny pores on the leaf surface through which gaseous exchange occurs.",
    "In anaerobic respiration in yeast, glucose is converted into ethanol and "
    "carbon dioxide.",
    "The filtration unit of the kidney is the nephron.",
]


def _checker() -> TopicalGroundingChecker:
    return TopicalGroundingChecker(LocalTfidfEmbedder(dim=64), SOURCE)


def test_grounded_claim_scores_above_fabricated_claim():
    checker = _checker()
    grounded = segment_claims(
        "Stomata are tiny pores on the leaf surface that allow gaseous exchange "
        "to take place.", "grounded")
    fabricated = segment_claims(
        "The Treaty of Versailles was signed in 1919 and imposed heavy "
        "reparations on Germany.", "fabricated")

    g = checker.check(grounded, threshold=0.0).score
    f = checker.check(fabricated, threshold=0.0).score
    assert g > f, f"grounded={g} should beat fabricated={f}"
    assert g - f > 0.15, "the check does not discriminate strongly enough"


def test_fabricated_claim_is_flagged_at_the_default_threshold():
    checker = _checker()
    claims = segment_claims(
        "The mitochondria of a plant cell contain exactly forty-two ribosomes "
        "arranged in a spiral pattern discovered by Dr Alvarez in 1987.", "fake")
    result = checker.check(claims, threshold=0.35)
    assert result.flagged, "an obviously fabricated claim slipped through"
    assert result.flagged[0].nearest, "a flag must cite its nearest source passage"


def test_teaching_instructions_are_exempted_not_flagged():
    claims = segment_claims(
        "Ask students to name three things a plant needs to make food. "
        "Write the word equation on the board in a single line. "
        "As an analogy, you might compare the leaf to a solar panel.",
        "teacher_script")
    assert claims, "segmentation produced nothing"
    assert all(c.kind == "pedagogy" for c in claims), \
        [f"{c.kind}: {c.text}" for c in claims]

    result = _checker().check(claims)
    assert result.checked == 0 and result.exempted == len(claims)


def test_mixed_text_separates_facts_from_pedagogy():
    claims = segment_claims(
        "Ask the class what happens to a plant kept in the dark. "
        "Glucose produced during photosynthesis is stored as starch in the leaf. "
        "Now write the balanced equation on the board.",
        "mixed")
    kinds = [c.kind for c in claims]
    assert kinds.count("factual") == 1
    assert kinds.count("pedagogy") == 2


@pytest.mark.parametrize("sentence", [
    "For example, the Treaty of Versailles was signed in 1919 and punished Germany.",
    "In review, plants absorb oxygen and release carbon dioxide in bright light.",
    "In practice the nephron pumps blood around the whole human body.",
    "Teacher: the mitochondria contain exactly forty-two ribosomes in a spiral.",
    '"The kidney produces bile that digests fat in the small intestine."',
])
def test_facts_do_not_escape_the_check_through_everyday_words(sentence):
    claims = segment_claims(sentence, "x")
    assert [c.kind for c in claims] == ["factual"]
    assert _checker().check(claims, threshold=0.35).checked == 1


@pytest.mark.parametrize("sentence", [
    "If students struggle, reteach the word equation with coloured counters.",
    "After this, ask students to label the parts of the leaf.",
])
def test_real_instructions_stay_exempt(sentence):
    assert [c.kind for c in segment_claims(sentence, "x")] == ["pedagogy"]


PARAPHRASES = [
    "Plants use sunlight, water and carbon dioxide to make glucose and release oxygen.",
    "Green plants make sugar from carbon dioxide and water using light energy.",
    "The nephron is the structure in the kidney that filters blood.",
    "Yeast turns glucose into ethanol and carbon dioxide when no oxygen is available.",
    "Leaves exchange gases through small openings called stomata.",
]


def _score(text: str) -> float:
    claims = segment_claims(text, "x")
    assert len(claims) == 1 and claims[0].kind == "factual"
    return _checker().check(claims, threshold=0.35).score


@pytest.mark.parametrize("claim", PARAPHRASES)
def test_true_paraphrases_pass_at_the_default_threshold(claim):
    assert 0.35 <= _score(claim) < 0.65


# ---------------------------------------------------------------------------
# KNOWN LIMITATION - these assert what the check does today, not what it should
# do. Every claim below is FALSE and every one passes, because cosine similarity
# sees shared vocabulary, not meaning. If an entailment tier is ever added,
# these are the tests that should start failing and be inverted.
# ---------------------------------------------------------------------------
INVERTED = [
    pytest.param("Photosynthesis uses glucose and oxygen in the presence of sunlight "
                 "and chlorophyll to produce carbon dioxide and water.", 0.92,
                 id="inputs_and_outputs_swapped"),
    pytest.param("Stomata are tiny pores on the leaf surface through which no gaseous "
                 "exchange occurs.", 1.00, id="negated_with_no"),
    pytest.param("In anaerobic respiration in yeast, ethanol and carbon dioxide are "
                 "converted into glucose.", 0.89, id="reaction_reversed"),
    pytest.param("The filtration unit of the kidney is not the nephron but the "
                 "alveolus.", 1.00, id="negated_and_replaced"),
    pytest.param("Oxygen is absorbed and carbon dioxide is released during "
                 "photosynthesis.", 0.45, id="gas_exchange_reversed"),
]


@pytest.mark.parametrize("claim, measured", INVERTED)
def test_known_limitation_inverted_facts_are_not_flagged(claim, measured):
    result = _checker().check(segment_claims(claim, "wrong"), threshold=0.35)
    assert result.checked == 1
    assert not result.flagged, "the check now catches this - update the README table"
    assert result.score == pytest.approx(measured, abs=0.01)


def test_known_limitation_no_threshold_separates_wrong_from_paraphrased():
    worst_inversion = max(_score(p.values[0]) for p in INVERTED)
    assert worst_inversion > max(_score(c) for c in PARAPHRASES)


def test_known_limitation_very_short_claims_are_never_scored():
    assert segment_claims("Oxygen is absorbed during photosynthesis.", "x") == []


# ---------------------------------------------------------------------------
def test_old_threshold_env_var_still_works_and_warns(monkeypatch):
    monkeypatch.delenv("TOPICAL_GROUNDING_THRESHOLD", raising=False)
    monkeypatch.setenv("FAITHFULNESS_THRESHOLD", "0.5")
    assert Settings().topical_grounding_threshold == 0.5
    assert any("TOPICAL_GROUNDING_THRESHOLD" in w for w in startup_warnings())
    monkeypatch.setenv("TOPICAL_GROUNDING_THRESHOLD", "0.2")
    assert Settings().topical_grounding_threshold == 0.2


def test_packages_written_before_the_rename_still_load():
    report = ValidationReport.model_validate({"faithfulness_score": 0.42})
    assert report.topical_grounding_score == 0.42
    assert "topical_grounding_score" in report.model_dump()
