"""Central config. Env-driven (12-factor); weights are exposed so scoring is transparent."""
import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Settings:
    retriever: str = field(default_factory=lambda: os.getenv("RETRIEVER", "tfidf"))
    w_must: float = 0.45
    w_nice: float = 0.15
    w_semantic: float = 0.40
    gate_threshold: float = 0.5   # below this must-have coverage, score is capped
    gate_cap: float = 40.0


settings = Settings()
