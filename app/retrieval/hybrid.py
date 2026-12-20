"""Hybrid = lexical + semantic, merged by Reciprocal Rank Fusion.

BM25 scores and cosine similarities live on different scales, so don't add them - fuse RANKS:
  rrf(d) = sum over retrievers 1 / (k + rank(d)),  k=60 (damps the head so no single list dominates)
"""
from ..core.models import Hit


def rrf(rankings: list[list[Hit]], k: int = 60) -> list[Hit]:
    fused: dict[str, float] = {}
    owner: dict[str, str] = {}
    for hits in rankings:
        for rank, h in enumerate(hits, start=1):
            fused[h.chunk_id] = fused.get(h.chunk_id, 0.0) + 1.0 / (k + rank)
            owner[h.chunk_id] = h.resume_id
    return [Hit(chunk_id=c, resume_id=owner[c], score=s) for c, s in sorted(fused.items(), key=lambda x: -x[1])]


class HybridRetriever:
    name = "hybrid"

    def __init__(self, parts) -> None:
        self.parts = parts

    def index(self, chunks):
        for p in self.parts:
            p.index(chunks)

    def search(self, query: str, k: int = 50):
        return rrf([p.search(query, k * 2) for p in self.parts])[:k]
