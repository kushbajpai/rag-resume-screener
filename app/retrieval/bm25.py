"""BM25: TF-IDF's smarter cousin. Term-frequency saturates (k1) and long docs are length-normalised (b).

  score(q,d) = sum_t idf(t) * tf*(k1+1) / (tf + k1*(1 - b + b*|d|/avgdl))
"""
import math
from collections import Counter

from ..core.models import Chunk, Hit
from .tfidf import tokenize


class BM25Retriever:
    name = "bm25"

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.chunks: list[Chunk] = []

    def index(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.docs = [Counter(tokenize(c.text)) for c in chunks]
        self.len = [sum(d.values()) for d in self.docs]
        self.avgdl = sum(self.len) / max(len(self.len), 1)
        df = Counter(t for d in self.docs for t in d)
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int = 50) -> list[Hit]:
        q = set(tokenize(query))
        scored = []
        for i, d in enumerate(self.docs):
            s = 0.0
            for t in q & d.keys():
                tf = d[t]
                s += self.idf[t] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.len[i] / self.avgdl))
            scored.append((s, i))
        scored.sort(reverse=True)
        return [Hit(chunk_id=self.chunks[i].id, resume_id=self.chunks[i].resume_id, score=s) for s, i in scored[:k]]
