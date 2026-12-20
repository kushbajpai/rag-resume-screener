"""Load heavy ML models in a background thread at startup (torch/transformers import is slow,
especially on Windows). The UI polls /api/health and shows a 'warming up' pill meanwhile."""
import threading

state = {"ready": False, "error": None}


def _load() -> None:
    try:
        from .embeddings import embedder
        from . import rerank
        embedder.embed(["warm up"])
        rerank._get()
        state["ready"] = True
    except Exception as e:  # models missing / offline first run
        state["error"] = str(e)


def start() -> None:
    threading.Thread(target=_load, daemon=True).start()
