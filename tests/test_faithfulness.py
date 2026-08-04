"""The grounding check must actually discriminate. This is the test that
matters: a fabricated claim has to score below a claim taken from the source,
and teaching instructions must be exempted rather than flagged."""

from app.rag.embedder import LocalTfidfEmbedder
from app.validation.faithfulness import FaithfulnessChecker, segment_claims

SOURCE = [
    "Photosynthesis uses carbon dioxide and water in the presence of sunlight "
    "and chlorophyll to produce glucose and oxygen.",
    "Stomata are tiny pores on the leaf surface through which gaseous exchange occurs.",
    "In anaerobic respiration in yeast, glucose is converted into ethanol and "
    "carbon dioxide.",
    "The filtration unit of the kidney is the nephron.",
]


def _checker() -> FaithfulnessChecker:
    return FaithfulnessChecker(LocalTfidfEmbedder(dim=64), SOURCE)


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
