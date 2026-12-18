"""In-memory hybrid vector store.

A real deployment would swap this for pgvector/Qdrant; the interface is kept
deliberately narrow (``add`` / ``search``) so that swap is a one-file change.
An in-memory store is the correct choice here because the corpus is a single
chapter (tens to low hundreds of chunks) and lives for one request.

Scoring blends vector cosine with BM25. By default the vectors are local TF-IDF,
so BOTH signals are lexical: the blend is two views of word overlap, not dense
semantic retrieval. The vectors are dense embeddings only when an API embedder
is active (EMBEDDING_BACKEND=api, or auto with an embeddings key). In either
case BM25 rescues exact matches on formula names, dates and proper nouns, which
matters a lot for humanities inputs.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from app.rag.chunker import Chunk
from app.rag.embedder import Embedder

_TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    vector: float = 0.0     # TF-IDF cosine by default; dense only with an API embedder
    bm25: float = 0.0


class VectorStore:
    def __init__(self, embedder: Embedder, *, alpha: float = 0.7) -> None:
        self.embedder = embedder
        self.alpha = alpha          # weight on the vector-cosine component
        self.chunks: list[Chunk] = []
        self._matrix: np.ndarray | None = None
        self._df: Counter[str] = Counter()
        self._doc_tokens: list[list[str]] = []
        self._avg_len: float = 1.0

    # ------------------------------------------------------------------
    def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        self.chunks = list(chunks)
        corpus = [c.text for c in self.chunks]
        self.embedder.fit(corpus)
        self._matrix = self.embedder.encode(corpus)

        self._doc_tokens = [_tokens(t) for t in corpus]
        self._df = Counter()
        for toks in self._doc_tokens:
            self._df.update(set(toks))
        self._avg_len = sum(len(t) for t in self._doc_tokens) / max(1, len(self._doc_tokens))

    # ------------------------------------------------------------------
    def _bm25(self, query: str, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        q_terms = set(_tokens(query))
        n = len(self._doc_tokens)
        scores = np.zeros(n, dtype=np.float32)
        if not q_terms or n == 0:
            return scores
        for i, toks in enumerate(self._doc_tokens):
            if not toks:
                continue
            tf = Counter(toks)
            dl = len(toks)
            s = 0.0
            for term in q_terms:
                f = tf.get(term, 0)
                if not f:
                    continue
                idf = math.log(1 + (n - self._df[term] + 0.5) / (self._df[term] + 0.5))
                s += idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * dl / self._avg_len))
            scores[i] = s
        mx = float(scores.max())
        return scores / mx if mx > 0 else scores

    def search(self, query: str, top_k: int = 6) -> list[ScoredChunk]:
        if self._matrix is None or not self.chunks:
            return []
        q = self.embedder.encode([query])[0]
        vector = self._matrix @ q
        vector = (vector + 1.0) / 2.0          # cosine [-1,1] -> [0,1]
        bm25 = self._bm25(query)
        combined = self.alpha * vector + (1 - self.alpha) * bm25
        order = np.argsort(-combined)[: max(1, top_k)]
        return [
            ScoredChunk(
                chunk=self.chunks[i],
                score=float(combined[i]),
                vector=float(vector[i]),
                bm25=float(bm25[i]),
            )
            for i in order
        ]

    def max_similarity(self, texts: list[str], reference: np.ndarray) -> np.ndarray:
        """Max cosine of each text against a reference matrix. Used by Stage 9."""
        if not texts or reference.size == 0:
            return np.zeros(len(texts), dtype=np.float32)
        vecs = self.embedder.encode(texts)
        sims = vecs @ reference.T
        return sims.max(axis=1)
