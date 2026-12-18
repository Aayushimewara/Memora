"""Real semantic embeddings (optional extra) and the factory that picks an embedder from the environment.

  MEMORA_EMBEDDER     hashing (default, offline, lexical) | st | st:<huggingface model name>
  MEMORA_MIN_COSINE   similarity floor for vector hits (default depends on the embedder; see below)

``st`` uses sentence-transformers (``pip install "memora[embeddings]"``); the default model is
all-MiniLM-L6-v2: small, Apache-2.0, runs on CPU. Models download from Hugging Face on first use.

The similarity floor decides when "nothing relevant" is returned instead of the least-bad match. The
default for sentence models (0.25) is a starting point, NOT a tuned value: cosine distributions differ per
model, so check it on your own data (``memora compare --min-cosine``)."""
from __future__ import annotations

import logging
import os
from typing import Mapping

import numpy as np

from .index import Embedder, HashingEmbedder

log = logging.getLogger("memora.embed")
DEFAULT_ST_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
ST_MIN_COSINE = 0.25


class SentenceTransformerEmbedder:
    """Pretrained sentence-transformer. Vectors are L2-normalised, so a dot product is the cosine similarity.
    ``persist`` tells Memora to store vectors in SQLite and only embed new or changed text."""
    persist = True

    def __init__(self, model_name: str = DEFAULT_ST_MODEL, device: str | None = None, batch_size: int = 64,
                 min_cosine: float = ST_MIN_COSINE, model=None):
        self.model_name, self.batch_size, self.min_cosine = model_name, batch_size, min_cosine
        self.name = f"st:{model_name}"
        self._device, self._model = device, model     # `model` lets tests inject a stand-in with .encode()

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                raise ImportError('sentence-transformers is not installed. Run: pip install "memora[embeddings]"') from e
            log.info("loading embedding model %s", self.model_name)
            self._model = SentenceTransformer(self.model_name, device=self._device)
        return self._model

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), np.float32)
        v = self._load().encode(list(texts), batch_size=self.batch_size, normalize_embeddings=True,
                                convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(v, dtype=np.float32)


def embedder_from_env(env: Mapping[str, str] | None = None) -> Embedder:
    env = os.environ if env is None else env
    spec = env.get("MEMORA_EMBEDDER", "hashing").strip()
    if spec == "hashing":
        emb: Embedder = HashingEmbedder()
    elif spec == "st" or spec.startswith("st:"):
        emb = SentenceTransformerEmbedder(spec[3:] or DEFAULT_ST_MODEL)
    else:
        raise ValueError(f"MEMORA_EMBEDDER must be 'hashing', 'st' or 'st:<model>', got {spec!r}")
    if env.get("MEMORA_MIN_COSINE"):
        try:
            emb.min_cosine = float(env["MEMORA_MIN_COSINE"])
        except ValueError as e:
            raise ValueError(f"invalid MEMORA_MIN_COSINE: {e}") from e
    return emb
