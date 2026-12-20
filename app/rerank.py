"""Cross-encoder reranking.

Bi-encoder (dense): query and doc embedded SEPARATELY -> fast, precomputable, coarse.
Cross-encoder:      query+doc read TOGETHER by one transformer -> slow, accurate.
So: cheap retriever pulls top-N, the cross-encoder re-scores only those N (latency budget).
"""
import os

from .core.models import Chunk, Hit
from .embeddings import _prefer_offline

MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
_model = None


def _get():
    global _model
    if _model is None:
        _prefer_offline(MODEL)
        from sentence_transformers import CrossEncoder
        _model = CrossEncoder(MODEL)
    return _model


class RerankRetriever:
    name = "rerank"

    def __init__(self, base, top_n: int = 40) -> None:
        self.base, self.top_n, self.chunks = base, top_n, {}

    def index(self, chunks: list[Chunk]) -> None:
        self.chunks = {c.id: c for c in chunks}
        self.base.index(chunks)

    def search(self, query: str, k: int = 50) -> list[Hit]:
        cands = self.base.search(query, self.top_n)
        if not cands:
            return []
        scores = _get().predict([(query[:1500], self.chunks[h.chunk_id].text) for h in cands], show_progress_bar=False)
        out = [Hit(chunk_id=h.chunk_id, resume_id=h.resume_id, score=float(s)) for h, s in zip(cands, scores)]
        return sorted(out, key=lambda h: -h.score)[:k]
