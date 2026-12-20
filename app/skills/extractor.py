"""Lexical skill extraction with word-boundary regex (so 'java' doesn't match 'javascript')."""
import re
from functools import lru_cache

from .taxonomy import TAXONOMY


@lru_cache(maxsize=1)
def _patterns() -> dict[str, re.Pattern]:
    pats = {}
    for canon, syns in TAXONOMY.items():
        forms = sorted({canon, *syns}, key=len, reverse=True)
        alt = "|".join(re.escape(f) for f in forms)
        pats[canon] = re.compile(rf"(?<![A-Za-z0-9+#.]){alt}(?![A-Za-z0-9+#])", re.I)
    return pats


def extract_skills(text: str) -> list[str]:
    return [s for s, p in _patterns().items() if p.search(text)]


def skills_in_line(line: str) -> list[str]:
    return extract_skills(line)
