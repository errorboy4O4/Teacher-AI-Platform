"""Embeddings with a zero-dependency local fallback.

``auto`` tries the configured API embedding model and silently degrades to a
local TF-IDF vectoriser if no key is present or the call fails. The local
vectors are lexical (word and character n-grams), not dense semantic embeddings;
above 200 chunks an SVD compresses them, which still only sees word co-occurrence.

The fallback is not just a stub: TF-IDF cosine similarity over a
single-document corpus is a legitimate lexical signal, and it keeps
the topical grounding check in Stage 9 working offline and at zero cost. Its
limitation (weak on pure paraphrase) is stated in the README.
"""

from __future__ import annotations

import logging
import sys
from typing import Sequence

import numpy as np

from app.config import Settings, settings as default_settings

log = logging.getLogger("tkp.rag.embed")


class Embedder:
    name = "base"

    def fit(self, corpus: Sequence[str]) -> None:  # pragma: no cover - interface
        ...

    def encode(self, texts: Sequence[str]) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError


def _l2(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


class LocalTfidfEmbedder(Embedder):
    """TF-IDF over word (1-2) and character (3-5) n-grams.

    Two calibration decisions, both driven by measurement rather than taste
    (see ``tests/test_topical_grounding.py``, which locks the behaviour in):

    1. **No SVD on small corpora.** A single chapter yields tens of chunks, so
       ``TruncatedSVD`` can only keep a handful of components and the resulting
       LSA space is degenerate - every vector ends up ~0.8 cosine from every
       other one, and the grounding check silently stops discriminating. Raw
       TF-IDF cosine separates cleanly at this scale (grounded ~0.89,
       paraphrase ~0.49, fabricated ~0.06 on the fixture set). SVD is therefore
       only engaged above ``svd_min_docs``, where it starts to earn its keep.

    2. **Character n-grams down-weighted to 0.25.** At equal weight they inject
       a similarity floor of ~0.2 between completely unrelated English
       sentences, which eats the margin the check depends on. At 0.25 they
       still absorb morphological variation ("photosynthesis" / "photosynthetic")
       without the floor.
    """

    name = "local:tfidf"

    def __init__(self, dim: int = 256, svd_min_docs: int = 200) -> None:
        self.dim = dim
        self.svd_min_docs = svd_min_docs
        self._svd = None
        self._fitted = False
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.pipeline import FeatureUnion
        except ImportError:      # the Vercel function leaves it out to fit the size limit
            from app.rag.tfidf import WordCharTfidf

            self._vec = WordCharTfidf(char_weight=0.25)
            self.svd_min_docs = sys.maxsize      # no SVD either; `name` then says plain tfidf
            return
        self._vec = FeatureUnion(
            [
                ("word", TfidfVectorizer(
                    ngram_range=(1, 2), sublinear_tf=True, min_df=1,
                    stop_words="english", strip_accents="unicode")),
                ("char", TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True,
                    min_df=1, strip_accents="unicode")),
            ],
            transformer_weights={"word": 1.0, "char": 0.25},
        )

    def fit(self, corpus: Sequence[str]) -> None:
        corpus = [c for c in corpus if c and c.strip()] or ["empty document"]
        X = self._vec.fit_transform(corpus)

        if len(corpus) >= self.svd_min_docs and X.shape[1] > self.dim:
            from sklearn.decomposition import TruncatedSVD

            n_comp = int(min(self.dim, min(X.shape) - 1))
            self._svd = TruncatedSVD(n_components=n_comp, random_state=0).fit(X)
            self.name = f"local:tfidf+svd{n_comp}"
            log.info("local embedder: %d docs -> SVD %d dims", len(corpus), n_comp)
        else:
            self._svd = None
            self.name = "local:tfidf"
            log.info("local embedder: %d docs -> sparse TF-IDF (%d features), "
                     "SVD skipped to preserve discrimination",
                     len(corpus), X.shape[1])
        self._fitted = True

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not self._fitted:
            self.fit(list(texts))
        texts = [t if (t and t.strip()) else "empty" for t in texts]
        X = self._vec.transform(texts)
        if self._svd is not None:
            return _l2(self._svd.transform(X))
        dense = X if isinstance(X, np.ndarray) else X.todense()
        return _l2(np.asarray(dense, dtype=np.float32))


class APIEmbedder(Embedder):
    """OpenAI-compatible /embeddings endpoint."""

    def __init__(self, s: Settings) -> None:
        self.s = s
        self.name = f"api:{s.embedding_model}"

    def fit(self, corpus: Sequence[str]) -> None:
        return None

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        import httpx

        out: list[list[float]] = []
        url = f"{self.s.embedding_base_url.rstrip('/')}/embeddings"
        headers = {"Authorization": f"Bearer {self.s.embedding_api_key}"}
        for i in range(0, len(texts), 96):          # batching = fewer round trips
            batch = [t[:8000] or "empty" for t in texts[i : i + 96]]
            r = self._post_with_retry(url, headers, batch)
            out.extend(d["embedding"] for d in r.json()["data"])
        return _l2(np.asarray(out, dtype=np.float32))

    def _post_with_retry(self, url: str, headers: dict, batch: list[str]):
        """Retry on 429/5xx with exponential backoff - free-tier embedding
        quotas are per-minute, so a short wait usually clears a 429."""
        import time

        import httpx

        delay = 2.0
        last: Exception | None = None
        for attempt in range(4):
            try:
                r = httpx.post(url, headers=headers, timeout=60,
                               json={"model": self.s.embedding_model, "input": batch})
                if r.status_code in (429, 500, 502, 503, 504):
                    raise httpx.HTTPStatusError(
                        f"retryable HTTP {r.status_code}", request=r.request, response=r)
                r.raise_for_status()
                return r
            except (httpx.HTTPStatusError, httpx.TransportError) as exc:
                last = exc
                if attempt < 3:
                    log.warning("embedding call failed (%s), retrying in %.0fs", exc, delay)
                    time.sleep(delay)
                    delay *= 2
        raise last  # type: ignore[misc]


def get_embedder(s: Settings | None = None) -> Embedder:
    s = s or default_settings
    backend = s.embedding_backend.lower()
    if backend == "local":
        return LocalTfidfEmbedder()
    if backend in {"api", "auto"} and s.embedding_api_key and not s.offline:
        emb = APIEmbedder(s)
        try:
            emb.encode(["healthcheck"])
            log.info("using API embedder %s", emb.name)
            return emb
        except Exception as exc:  # noqa: BLE001
            if backend == "api":
                raise
            log.warning("API embedder unavailable (%s); falling back to local", exc)
    return LocalTfidfEmbedder()