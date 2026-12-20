"""Orchestrates ingest -> retrieve -> score -> explain. Depends only on interfaces."""
import re
import uuid

from .core.models import CandidateResult, Chunk, Evidence, JobSpec, Resume
from .ingest.parsers import guess_name, parse_bytes
from .jd import parse_jd
from .retrieval.factory import get_retriever
from .scoring import coverage, final_score
from .skills.extractor import extract_skills


class Pipeline:
    def __init__(self) -> None:
        self.resumes: dict[str, Resume] = {}

    # ---- ingest ----
    def add_resume(self, filename: str, data: bytes) -> Resume:
        text, warnings = parse_bytes(filename, data)
        r = Resume(id=uuid.uuid4().hex[:8], name=guess_name(text, filename), filename=filename,
                   text=text, skills=extract_skills(text), warnings=warnings)
        self.resumes[r.id] = r
        return r

    def delete(self, rid: str | None = None) -> None:
        if rid is None:
            self.resumes.clear()
        else:
            self.resumes.pop(rid, None)

    def chunks(self) -> list[Chunk]:
        # Stage 1: one chunk per resume. Stage 3 replaces this with section-aware chunking.
        return [Chunk(id=f"{r.id}:0", resume_id=r.id, text=r.text) for r in self.resumes.values()]

    # ---- screen ----
    def screen(self, jd_text: str, mode: str = "tfidf", top_k: int = 20,
               must: list[str] | None = None, nice: list[str] | None = None) -> tuple[JobSpec, list[CandidateResult]]:
        job = parse_jd(jd_text)
        if must is not None:
            job.must = must
        if nice is not None:
            job.nice = nice
        if not self.resumes:
            return job, []
        retriever = get_retriever(mode)
        retriever.index(self.chunks())
        hits = retriever.search(jd_text, k=len(self.resumes) * 5)
        best: dict[str, float] = {}
        for h in hits:
            best[h.resume_id] = max(best.get(h.resume_id, 0.0), h.score)
        top = max(best.values(), default=0.0) or 1.0

        results = []
        for rid, r in self.resumes.items():
            have = set(r.skills)
            sem = best.get(rid, 0.0) / top
            mc, nc = coverage(job.must, have), coverage(job.nice, have)
            score, gated = final_score(mc, nc, sem, has_nice=bool(job.nice))
            matched = [s for s in job.must if s in have]
            missing = [s for s in job.must if s not in have]
            results.append(CandidateResult(
                resume_id=rid, name=r.name, score=score, gated=gated,
                breakdown={"must_have": round(mc, 2), "nice_to_have": round(nc, 2), "semantic": round(sem, 2)},
                matched=matched, missing=missing, nice_matched=[s for s in job.nice if s in have],
                evidence=self._evidence(r, matched + [s for s in job.nice if s in have]),
                explanation=self._explain(job, matched, missing, sem, mode, gated)))
        results.sort(key=lambda c: -c.score)
        return job, results[:top_k]

    @staticmethod
    def _evidence(r: Resume, skills: list[str], n: int = 3) -> list[Evidence]:
        scored = []
        for line in r.text.splitlines():
            line = line.strip(" -•*\t")
            if len(line) < 25:
                continue
            found = [s for s in skills if s in extract_skills(line)]
            if found:
                scored.append((len(found), line))
        scored.sort(key=lambda x: -x[0])
        return [Evidence(text=t) for _, t in scored[:n]]

    @staticmethod
    def _explain(job: JobSpec, matched: list[str], missing: list[str], sem: float, mode: str, gated: bool) -> str:
        parts = [f"Covers {len(matched)}/{len(job.must)} must-have skills."]
        if missing:
            parts.append(f"Not evidenced: {', '.join(missing)}.")
        parts.append(f"Text similarity to the JD is {sem:.0%} of the best candidate ({mode}).")
        if gated:
            parts.append("Score capped: fewer than half of the must-haves were found.")
        return " ".join(parts)


pipeline = Pipeline()
