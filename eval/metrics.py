"""Ranking metrics. rels = graded relevance of results in ranked order (2=great, 1=adjacent, 0=no)."""
import math


def precision_at_k(rels: list[int], k: int, thresh: int = 2) -> float:
    return sum(r >= thresh for r in rels[:k]) / k


def dcg(rels: list[int], k: int) -> float:
    return sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(rels[:k]))


def ndcg_at_k(rels: list[int], k: int) -> float:
    ideal = dcg(sorted(rels, reverse=True), k)
    return dcg(rels, k) / ideal if ideal else 0.0


def mrr(rels: list[int], thresh: int = 2) -> float:
    return next((1 / (i + 1) for i, r in enumerate(rels) if r >= thresh), 0.0)
