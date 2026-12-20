"""The ONLY place that maps a mode name to an implementation (+ the chunking it needs)."""
from .base import Retriever
from .tfidf import TfidfRetriever

MODES = {
    "tfidf": {"label": "1 · TF-IDF keyword baseline", "chunking": "whole"},
    "dense_whole": {"label": "2 · Dense embeddings (whole resume)", "chunking": "whole"},
    "dense": {"label": "3 · Dense + section chunks", "chunking": "section"},
    "bm25": {"label": "4a · BM25 + section chunks", "chunking": "section"},
    "hybrid": {"label": "4b · Hybrid BM25+Dense (RRF)", "chunking": "section"},
    "hybrid_rerank": {"label": "4c · Hybrid + cross-encoder rerank", "chunking": "section"},
}


def get_retriever(mode: str) -> Retriever:
    if mode == "tfidf":
        return TfidfRetriever()
    if mode in ("dense", "dense_whole"):
        from .dense import DenseRetriever
        return DenseRetriever()
    if mode == "bm25":
        from .bm25 import BM25Retriever
        return BM25Retriever()
    if mode in ("hybrid", "hybrid_rerank"):
        from .bm25 import BM25Retriever
        from .dense import DenseRetriever
        from .hybrid import HybridRetriever
        h = HybridRetriever([BM25Retriever(), DenseRetriever()])
        if mode == "hybrid_rerank":
            from ..rerank import RerankRetriever
            return RerankRetriever(h)
        return h
    raise ValueError(f"unknown retriever mode: {mode}")
