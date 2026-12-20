"""Parse a job description into must-have vs nice-to-have skills (heuristic, user-overridable)."""
import re

from .core.models import JobSpec
from .skills.extractor import extract_skills

NICE = re.compile(r"nice[- ]to[- ]have|preferred|bonus|plus\b|good to have|desirable|a plus", re.I)
MUST = re.compile(r"required|requirements|must|you have|qualifications|what you.ll need|responsibilities", re.I)


def parse_jd(text: str) -> JobSpec:
    section = "must"
    must: list[str] = []
    nice: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        is_header = len(stripped) < 60 and (stripped.endswith(":") or stripped.isupper() or stripped.startswith("#"))
        if is_header:
            if NICE.search(stripped):
                section = "nice"
            elif MUST.search(stripped):
                section = "must"
        target = nice if (section == "nice" or NICE.search(stripped)) and not is_header else must
        for s in extract_skills(stripped):
            if s not in must and s not in nice:
                target.append(s)
    return JobSpec(text=text, must=must, nice=nice)
