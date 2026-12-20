"""Chunking: how you cut documents decides what retrieval can find.

- whole:   one chunk per resume. Simple, but embedding models truncate (MiniLM: 256 tokens) and one
           strong sentence is diluted by everything around it.
- section: split on resume headers (SKILLS / EXPERIENCE / ...), then one chunk per bullet/paragraph,
           prefixed with its section name. Sharp evidence + citable ids.
"""
import re

from ..core.models import Chunk

HEADER = re.compile(r"^[A-Z][A-Z &/]{2,30}$")


def chunk_resume(resume_id: str, text: str, strategy: str = "section", max_words: int = 120) -> list[Chunk]:
    if strategy == "whole":
        return [Chunk(id=f"{resume_id}:0", resume_id=resume_id, text=text)]
    section, buf, out = "HEADER", [], []

    def flush():
        body = " ".join(buf).strip()
        buf.clear()
        if len(body) < 15:
            return
        words = body.split()
        for i in range(0, len(words), max_words):  # long paragraphs: fixed windows
            piece = " ".join(words[i:i + max_words])
            out.append(Chunk(id=f"{resume_id}:{len(out)}", resume_id=resume_id, section=section.title(),
                             text=f"{section.title()}: {piece}"))

    for line in text.splitlines():
        s = line.strip()
        if HEADER.match(s):
            flush()
            section = s
        elif re.match(r"^[-•*]\s+", s):  # each bullet is its own chunk
            flush()
            buf.append(re.sub(r"^[-•*]\s+", "", s))
            flush()
        elif s:
            buf.append(s)
        else:
            flush()
    flush()
    return out
