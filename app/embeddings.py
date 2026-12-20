"""Embeddings: text -> dense vector where *meaning* is geometry.

all-MiniLM-L6-v2: 384 dims, ~80MB, CPU-friendly. Vectors are L2-normalised so cosine == dot product.
Loaded lazily (torch import is slow) and cached per text (resumes are re-screened often).
"""
import os
from pathlib import Path

import numpy as np

MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")


def _prefer_offline(model: str) -> None:
    cache = Path(os.getenv("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    if (cache / ("models--" + model.replace("/", "--"))).exists():
        os.environ.setdefault("HF_HUB_OFFLINE", "1")


class Embedder:
    def __init__(self, model_name: str = MODEL) -> None:
        self.model_name, self._model, self._cache = model_name, None, {}

    @property
    def model(self):
        if self._model is None:
            _prefer_offline(self.model_name)
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed(self, texts: list[str]) -> np.ndarray:
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            vecs = self.model.encode(missing, normalize_embeddings=True, show_progress_bar=False)
            self._cache.update(zip(missing, vecs))
        return np.array([self._cache[t] for t in texts])


embedder = Embedder()
