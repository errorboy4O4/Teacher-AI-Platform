"""The local embedder's TF-IDF without scikit-learn, for size-limited hosts.

scikit-learn and SciPy are about 145 MB installed. Vercel ships a Python function
as one bundle up to 225 MB, and with them this project needs 320 MB. Only a
default-settings TF-IDF is used, so this module computes the same numbers with
NumPy. ``LocalTfidfEmbedder`` uses it only when scikit-learn is not installed, and
``tests/test_tfidf.py`` checks it against scikit-learn on the real corpora.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Callable, Sequence

import numpy as np

# scikit-learn's English list (BSD-3-Clause), so both paths drop the same words.
STOP_WORDS = frozenset("""
    a about above across after afterwards again against all almost alone along already
    also although always am among amongst amoungst amount an and another any anyhow
    anyone anything anyway anywhere are around as at back be became because become
    becomes becoming been before beforehand behind being below beside besides between
    beyond bill both bottom but by call can cannot cant co con could couldnt cry de
    describe detail do done down due during each eg eight either eleven else elsewhere
    empty enough etc even ever every everyone everything everywhere except few fifteen
    fifty fill find fire first five for former formerly forty found four from front full
    further get give go had has hasnt have he hence her here hereafter hereby herein
    hereupon hers herself him himself his how however hundred i ie if in inc indeed
    interest into is it its itself keep last latter latterly least less ltd made many
    may me meanwhile might mill mine more moreover most mostly move much must my myself
    name namely neither never nevertheless next nine no nobody none noone nor not
    nothing now nowhere of off often on once one only onto or other others otherwise our
    ours ourselves out over own part per perhaps please put rather re same see seem
    seemed seeming seems serious several she should show side since sincere six sixty so
    some somehow someone something sometime sometimes somewhere still such system take
    ten than that the their them themselves then thence there thereafter thereby
    therefore therein thereupon these they thick thin third this those though three
    through throughout thru thus to together too top toward towards twelve twenty two un
    under until up upon us very via was we well were what whatever when whence whenever
    where whereafter whereas whereby wherein whereupon wherever whether which while
    whither who whoever whole whom whose why will with within without would yet you your
    yours yourself yourselves
""".split())

_TOKEN = re.compile(r"(?u)\b\w\w+\b")


def _normalise(text: str) -> str:
    text = text.lower()
    if text.isascii():
        return text
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def _word_terms(text: str) -> list[str]:
    """Words and word pairs, stop words removed first."""
    words = [w for w in _TOKEN.findall(text) if w not in STOP_WORDS]
    return words + [f"{a} {b}" for a, b in zip(words, words[1:])]


def _char_terms(text: str) -> list[str]:
    """3 to 5 character pieces inside each space-padded word."""
    out: list[str] = []
    for word in text.split():
        padded = f" {word} "
        for n in range(3, 6):
            if len(padded) <= n:
                out.append(padded)       # counted once, not once per length
                break
            out += [padded[i:i + n] for i in range(len(padded) - n + 1)]
    return out


class _Tfidf:
    """Sublinear term frequency, smoothed idf, unit-length rows."""

    def __init__(self, terms: Callable[[str], list[str]]) -> None:
        self._terms = terms
        self._vocabulary: dict[str, int] = {}
        self._idf = np.zeros(0)

    def fit(self, corpus: Sequence[str]) -> None:
        df = Counter(t for doc in corpus for t in set(self._terms(_normalise(doc))))
        self._vocabulary = {t: i for i, t in enumerate(sorted(df))}
        counts = np.array([df[t] for t in self._vocabulary], dtype=np.float64)
        self._idf = np.log((1 + len(corpus)) / (1 + counts)) + 1

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        rows = np.zeros((len(texts), len(self._vocabulary)))
        for row, text in zip(rows, texts):
            for term, n in Counter(self._terms(_normalise(text))).items():
                if (column := self._vocabulary.get(term)) is not None:
                    row[column] = 1 + np.log(n)
        rows *= self._idf
        norms = np.linalg.norm(rows, axis=1, keepdims=True)
        return rows / np.where(norms == 0, 1.0, norms)


class WordCharTfidf:
    """Drop-in for the FeatureUnion in ``LocalTfidfEmbedder``; returns dense arrays."""

    def __init__(self, char_weight: float) -> None:
        self._char_weight = char_weight
        self._word, self._char = _Tfidf(_word_terms), _Tfidf(_char_terms)

    def fit_transform(self, corpus: Sequence[str]) -> np.ndarray:
        self._word.fit(corpus)
        self._char.fit(corpus)
        return self.transform(corpus)

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        return np.hstack([self._word.transform(texts),
                          self._char_weight * self._char.transform(texts)])
