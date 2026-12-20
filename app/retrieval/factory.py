"""The ONLY place that maps a mode name to an implementation."""
from .base import Retriever
from .tfidf import TfidfRetriever

MODES = {"tfidf": "TF-IDF (keyword baseline)"}


def get_retriever(mode: str) -> Retriever:
    if mode == "tfidf":
        return TfidfRetriever()
    raise ValueError(f"unknown retriever mode: {mode}")
