"""Redact identifying info BEFORE indexing so retrieval/scoring can't depend on it.
Names, emails, phones and URLs never reach the embedder, ranker or LLM."""
import re

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE = re.compile(r"(?<!\d)(?:\+?\d[\d\s().-]{8,}\d)(?!\d)")
URL = re.compile(r"https?://\S+|www\.\S+|linkedin\.com/\S+|github\.com/\S+", re.I)


def redact(text: str, name: str = "") -> str:
    lines = text.splitlines()
    if name and lines and lines[0].strip() == name:
        lines = lines[1:]  # drop the name header line
    out = "\n".join(lines)
    for pat, tag in ((EMAIL, "[email]"), (PHONE, "[phone]"), (URL, "[link]")):
        out = pat.sub(tag, out)
    return out
