"""Topical grounding check.

Answers one question: does each generated subject-matter statement talk about
what the source talks about? It is cosine similarity, not entailment. It
catches invented or off-topic material; it does NOT catch a wrong statement
made in the chapter's own vocabulary.

The FAQ draws the line precisely: subject-matter content must be faithful to
the primary source, while pedagogy (activities, analogies, question design,
motivation) may come from outside knowledge. A naive "embed everything and
compare" check therefore produces mostly false positives - it flags every good
teaching instruction as unsupported.

So this runs in two steps:

  1. **Claim segmentation.** Split generated text into sentences and keep only
     those that ASSERT SUBJECT MATTER. Imperatives aimed at the teacher
     ("Ask students to...", "Write on the board..."), explicitly-marked
     analogies, and questions are classified as pedagogy and exempted - which
     is exactly the carve-out the brief allows.

  2. **Grounding score.** Embed each retained claim and take its maximum cosine
     similarity against the grounding corpus (source chunks + the extracted
     knowledge base). Claims below the threshold are flagged with their nearest
     source passage attached, so a human can adjudicate rather than just see a
     number.

Honest limitations, stated here and in the README:
  * Inverted facts pass. "Photosynthesis uses glucose and oxygen ... to produce
    carbon dioxide and water" scores 0.92, above any genuine paraphrase we
    measured, so no threshold can fix it. The known-limitation tests in
    ``tests/test_topical_grounding.py`` pin this down. The upgrade is an NLI or
    LLM-judge entailment pass; it is NOT built. The seam for it is
    ``TopicalGroundingChecker.check``, where each claim already carries its
    nearest source passage - the exact pair an entailment model needs.
  * Statements under six words are dropped by segmentation and never scored.
  * With the local TF-IDF embedder the signal is lexical, so heavy paraphrase
    depresses scores. Threshold defaults are tuned conservatively for that.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Iterable, Optional

import numpy as np

from app.config import settings
from app.rag.embedder import Embedder

log = logging.getLogger("tkp.validate.topical_grounding")

_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")

# Sentences that instruct the teacher are pedagogy, not factual claims.
_PEDAGOGY_LEAD = re.compile(
    r"^\s*(ask|tell|invite|have|let|write|draw|divide|group|pair|show|display|"
    r"distribute|collect|circulate|prompt|encourage|remind|begin|start|open|"
    r"close|recap|review|call|pause|wait|check|elicit|model|demonstrate|assign|"
    r"give|hand|read out|point|discuss|brainstorm|note that|emphasise|emphasize|"
    r"make sure|ensure|allow|spend|use the|now|next|finally|then)\b",
    re.IGNORECASE,
)
_PEDAGOGY_MARKER = re.compile(
    r"\b("
    r"as an analogy|you might compare|think of it like|imagine|"
    r"for example|everyday example|classroom example|"
    r"student:|teacher:|expected:|"
    r"diagnostic|remedial|remediation|"
    r"success criteria|rubric|marks?\b|"
    r"students will|by the end of this period|"
    r"learning objective|homework|exit ticket|entry ticket|"
    r"group work|worksheet|role play|discussion|"
    r"ask students|invite students|tell students|"
    r"if students struggle|reteach|review|practice|"
    r"diagnostic|remedial|remediation|"
    r"student:|teacher:|expected:|"
    r"ask students|invite students|tell students"
    r")\b",
    re.IGNORECASE,
)
_MIN_WORDS = 6


@dataclass
class Claim:
    text: str
    location: str
    kind: str = "factual"          # factual | pedagogy
    score: float = 0.0
    nearest: Optional[str] = None


@dataclass
class TopicalGroundingResult:
    score: float = 0.0
    checked: int = 0
    exempted: int = 0
    flagged: list[Claim] = field(default_factory=list)
    per_location: dict[str, float] = field(default_factory=dict)


def segment_claims(text: str, location: str) -> list[Claim]:
    """Split text and label sentences as factual or pedagogical."""
    claims: list[Claim] = []

    cleaned = re.sub(r"\s+", " ", text or "").strip()

    for raw in _SENT.split(cleaned):
        sentence = raw.strip(" -•\t")

        if len(sentence.split()) < _MIN_WORDS:
            continue

        kind = "factual"

        if (
            sentence.endswith("?")
            or _PEDAGOGY_LEAD.match(sentence)
            or _PEDAGOGY_MARKER.search(sentence)
            or sentence.startswith(
                ("Student:", "Teacher:", '"', "'")
            )
        ):
            kind = "pedagogy"

        claims.append(
            Claim(
                text=sentence,
                location=location,
                kind=kind,
            )
        )

    return claims


class TopicalGroundingChecker:
    def __init__(self, embedder: Embedder, grounding_corpus: Iterable[str]) -> None:
        self.embedder = embedder
        self.corpus = [c for c in grounding_corpus if c and c.strip()]
        self._matrix: np.ndarray | None = None
        if self.corpus:
            self._matrix = self.embedder.encode(self.corpus)

    def check(
        self, claims: list[Claim], threshold: float | None = None
    ) -> TopicalGroundingResult:
        threshold = settings.topical_grounding_threshold if threshold is None else threshold
        result = TopicalGroundingResult()

        factual = [c for c in claims if c.kind == "factual"]
        result.exempted = len(claims) - len(factual)
        if not factual or self._matrix is None:
            result.score = 1.0 if not factual else 0.0
            return result

        vecs = self.embedder.encode([c.text for c in factual])
        sims = vecs @ self._matrix.T          # both L2-normalised -> cosine
        best_idx = sims.argmax(axis=1)
        best = sims.max(axis=1)

        by_loc: dict[str, list[float]] = {}
        for claim, s, j in zip(factual, best, best_idx):
            claim.score = float(s)
            claim.nearest = self.corpus[int(j)][:300]
            by_loc.setdefault(claim.location, []).append(claim.score)
            if claim.score < threshold:
                result.flagged.append(claim)

        result.checked = len(factual)
        result.score = float(np.mean(best))
        result.per_location = {k: round(float(np.mean(v)), 4) for k, v in by_loc.items()}
        log.info("topical grounding: %d claims checked, %d exempted as pedagogy, "
                 "mean=%.3f, flagged=%d",
                 result.checked, result.exempted, result.score, len(result.flagged))
        return result
