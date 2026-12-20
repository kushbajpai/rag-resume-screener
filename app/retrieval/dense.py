"""Dense retrieval: embed chunks, store in Chroma (ANN index), embed the query, take nearest neighbours.

Why a vector DB? At 30 resumes brute force is fine; at 3M you need an ANN index (HNSW) - Chroma gives
that plus persistence and metadata filters behind the same interface."""
import uuid

import chromadb
from chromadb.config import Settings as ChromaSettings

from ..core.models import Chunk, Hit
from ..embeddings import embedder

_client = chromadb.EphemeralClient(ChromaSettings(anonymized_telemetry=False))


class DenseRetriever:
    name = "dense"

    def __init__(self) -> None:
        self.col = None
        self.chunks: dict[str, Chunk] = {}

    def index(self, chunks: list[Chunk]) -> None:
        self.chunks = {c.id: c for c in chunks}
        self.col = _client.create_collection(f"c{uuid.uuid4().hex}", metadata={"hnsw:space": "cosine"})
        if chunks:
            self.col.add(ids=[c.id for c in chunks], embeddings=embedder.embed([c.text for c in chunks]).tolist(),
                         documents=[c.text for c in chunks], metadatas=[{"resume_id": c.resume_id} for c in chunks])

    def search(self, query: str, k: int = 50) -> list[Hit]:
        if not self.chunks:
            return []
        r = self.col.query(query_embeddings=embedder.embed([query]).tolist(), n_results=min(k, len(self.chunks)))
        return [Hit(chunk_id=i, resume_id=self.chunks[i].resume_id, score=1 - d)  # cosine distance -> similarity
                for i, d in zip(r["ids"][0], r["distances"][0])]

    def __del__(self):
        try:
            _client.delete_collection(self.col.name)
        except Exception:
            pass
