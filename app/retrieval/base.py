"""The contract every retriever honours. Each stage adds ONE class implementing this."""
from typing import Protocol

from ..core.models import Chunk, Hit


class Retriever(Protocol):
    name: str

    def index(self, chunks: list[Chunk]) -> None: ...

    def search(self, query: str, k: int = 50) -> list[Hit]: ...
