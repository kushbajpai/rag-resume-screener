"""Transparent scoring: recruiters must be able to see HOW a number was produced."""
from .config import settings


def coverage(required: list[str], have: set[str]) -> float:
    return 1.0 if not required else sum(1 for s in required if s in have) / len(required)


def final_score(must_cov: float, nice_cov: float, semantic: float, has_nice: bool = True) -> tuple[float, bool]:
    wm, wn, ws = settings.w_must, settings.w_nice, settings.w_semantic
    if not has_nice:  # redistribute nice weight proportionally
        wm, ws = wm / (wm + ws), ws / (wm + ws)
        wn = 0.0
    score = 100 * (wm * must_cov + wn * nice_cov + ws * semantic)
    gated = must_cov < settings.gate_threshold
    if gated:
        score = min(score, settings.gate_cap)
    return round(score, 1), gated
