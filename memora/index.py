"""Search indexes over episodes: BM25 (sparse) and a hashing embedder (dense-style).

HashingEmbedder is *lexical*: it hashes word stems and character trigrams into a fixed-size
vector. It tolerates typos and inflection, but it is NOT a semantic embedding model. Plug in a real
one (anything with `embed(list[str]) -> ndarray`) via `Memora(embedder=...)`."""
from __future__ import annotations

import zlib
from typing import Protocol

import numpy as np

from .text import content_stems


class Embedder(Protocol):
    """Anything with ``embed``. Optional attributes: ``name`` (identifies the model in stored vectors),
    ``min_cosine`` (similarity floor for vector hits) and ``persist`` (store vectors in SQLite)."""
    def embed(self, texts: list[str]) -> np.ndarray: ...


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.n = len(docs)
        self.k1, self.b = k1, b
        self.dl = np.array([len(d) for d in docs], dtype=float)
        self.avg = float(self.dl.mean()) if self.n else 0.0
        post: dict[str, dict[int, int]] = {}
        for i, d in enumerate(docs):
            for t in d:
                post.setdefault(t, {})
                post[t][i] = post[t].get(i, 0) + 1
        self.post = {t: (np.fromiter(p.keys(), int), np.fromiter(p.values(), float)) for t, p in post.items()}

    def scores(self, query_tokens: list[str]) -> np.ndarray:
        s = np.zeros(self.n)
        for t in set(query_tokens):
            if t not in self.post:
                continue
            idx, tf = self.post[t]
            idf = np.log(1 + (self.n - len(idx) + 0.5) / (len(idx) + 0.5))
            norm = tf + self.k1 * (1 - self.b + self.b * self.dl[idx] / (self.avg or 1.0))
            s[idx] += idf * tf * (self.k1 + 1) / norm
        return s


class HashingEmbedder:
    name = "hashing-lexical"
    min_cosine = 0.12      # the original MIN_COSINE; tuned for this embedder only
    persist = False        # cheap to recompute, so its vectors are not stored in SQLite

    def __init__(self, dim: int = 2048):
        self.dim = dim

    def _feats(self, text: str):
        for w in content_stems(text):
            yield w, 1.0
            p = f"^{w}$"
            for i in range(len(p) - 2):
                yield p[i : i + 3], 0.5

    def embed(self, texts: list[str]) -> np.ndarray:
        m = np.zeros((len(texts), self.dim), dtype=np.float32)
        for r, t in enumerate(texts):
            for f, w in self._feats(t):
                h = zlib.crc32(f.encode())
                m[r, h % self.dim] += w if (h >> 16) & 1 else -w
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.where(norms == 0, 1, norms)
