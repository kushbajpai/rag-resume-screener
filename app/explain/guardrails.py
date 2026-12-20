"""Guardrails: never show an LLM claim we can't trace to evidence.

Checks per sentence: (1) has a [cN] citation, (2) the cited chunk exists, (3) the sentence is semantically
close to the cited chunk (embedding cosine >= threshold). Any failure -> reject whole answer -> template fallback.
"""
import re

import numpy as np

from ..core.models import Evidence

CITE = re.compile(r"\[c(\d+)\]")
MIN_SIM = 0.30


def validate(text: str, evidence: list[Evidence], embed=None, min_sim: float = MIN_SIM) -> tuple[bool, list[str]]:
    problems: list[str] = []
    ids = {e.cite for e in evidence}
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if not sentences:
        return False, ["empty answer"]
    by_cite = {e.cite: e for e in evidence}
    for s in sentences:
        cites = [f"c{n}" for n in CITE.findall(s)]
        if not cites:
            problems.append(f"uncited claim: {s[:60]}")
            continue
        for c in cites:
            if c not in ids:
                problems.append(f"unknown citation {c}")
            elif embed is not None:
                v = embed([CITE.sub("", s), by_cite[c].text])
                if float(np.dot(v[0], v[1])) < min_sim:
                    problems.append(f"{c} does not support: {s[:60]}")
    return not problems, problems
