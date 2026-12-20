"""TF-IDF + cosine similarity, written by hand with numpy (no sklearn) so every step is visible.

  tf(t,d)  = count of t in d / len(d)
  idf(t)   = ln((1+N)/(1+df(t))) + 1          (smoothed)
  vector   = tf * idf, L2-normalised  -> dot product == cosine similarity
"""
import math
import re
from collections import Counter

import numpy as np

from ..core.models import Chunk, Hit

STOP = set("a an the and or of to in for with on at by from is are was were be as it this that we you our your will can".split())
TOKEN = re.compile(r"[a-z0-9+#.]+")


def tokenize(text: str) -> list[str]:
    return [t.strip(".") for t in TOKEN.findall(text.lower()) if t.strip(".") and t not in STOP]


class TfidfRetriever:
    name = "tfidf"

    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray = np.zeros(0)
        self.matrix: np.ndarray = np.zeros((0, 0))

    def _vec(self, tokens: list[str]) -> np.ndarray:
        v = np.zeros(len(self.vocab))
        counts = Counter(t for t in tokens if t in self.vocab)
        n = max(len(tokens), 1)
        for t, c in counts.items():
            v[self.vocab[t]] = (c / n) * self.idf[self.vocab[t]]
        norm = np.linalg.norm(v)
        return v / norm if norm else v

    def index(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        docs = [tokenize(c.text) for c in chunks]
        df = Counter(t for d in docs for t in set(d))
        self.vocab = {t: i for i, t in enumerate(sorted(df))}
        n = len(docs)
        self.idf = np.array([math.log((1 + n) / (1 + df[t])) + 1 for t in self.vocab])
        self.matrix = np.array([self._vec(d) for d in docs]) if docs else np.zeros((0, 0))

    def search(self, query: str, k: int = 50) -> list[Hit]:
        if not self.chunks:
            return []
        sims = self.matrix @ self._vec(tokenize(query))
        order = np.argsort(-sims)[:k]
        return [Hit(chunk_id=self.chunks[i].id, resume_id=self.chunks[i].resume_id, score=float(sims[i])) for i in order]
