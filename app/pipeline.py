"""Orchestrates ingest -> retrieve -> score -> explain. Depends only on interfaces."""
import re
import uuid

from .core.models import CandidateResult, Chunk, Evidence, JobSpec, Resume
from .ingest.parsers import guess_name, parse_bytes
from .explain.explainer import explain
from .jd import parse_jd
from .llm.providers import get_llm
from .ingest.chunker import chunk_resume
from .ingest.pii import redact
from .retrieval.factory import MODES, get_retriever
from .scoring import coverage, final_score
from .skills.extractor import extract_skills


def rollup(hits) -> tuple[dict[str, float], dict[str, list[str]]]:
    """Chunk scores -> resume score: best chunk + 0.3 * mean of the top-3 (rewards breadth, not one lucky line)."""
    per: dict[str, list] = {}
    for h in sorted(hits, key=lambda h: -h.score):
        per.setdefault(h.resume_id, []).append(h)
    score = {r: hs[0].score + 0.3 * sum(x.score for x in hs[:3]) / len(hs[:3]) for r, hs in per.items()}
    return score, {r: [h.chunk_id for h in hs] for r, hs in per.items()}


def useful(chunk_ids: list[str], by_id: dict) -> list[str]:
    """Evidence worth showing: skip boilerplate sections and fragments too short to prove anything."""
    return [c for c in chunk_ids if by_id[c].section not in ("Summary", "Education", "Header") and len(by_id[c].text) >= 60]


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

    def chunks(self, strategy: str = "whole") -> list[Chunk]:
        return [c for r in self.resumes.values() for c in chunk_resume(r.id, redact(r.text, r.name), strategy)]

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
        chunks = self.chunks(MODES[mode]["chunking"])
        by_id = {c.id: c for c in chunks}
        retriever.index(chunks)
        hits = retriever.search(jd_text, k=len(chunks))
        best, top_chunks = rollup(hits)
        lo, hi = min(best.values(), default=0.0), max(best.values(), default=0.0)

        results = []
        for rid, r in self.resumes.items():
            have = set(r.skills)
            sem = (best.get(rid, lo) - lo) / (hi - lo) if hi > lo else 1.0
            mc, nc = coverage(job.must, have), coverage(job.nice, have)
            score, gated = final_score(mc, nc, sem, has_nice=bool(job.nice))
            matched = [s for s in job.must if s in have]
            missing = [s for s in job.must if s not in have]
            results.append(CandidateResult(
                resume_id=rid, name=r.name, score=score, gated=gated,
                breakdown={"must_have": round(mc, 2), "nice_to_have": round(nc, 2), "semantic": round(sem, 2)},
                matched=matched, missing=missing, nice_matched=[s for s in job.nice if s in have],
                evidence=(self._evidence(r, matched + [s for s in job.nice if s in have]) if MODES[mode]["chunking"] == "whole"
                          else [Evidence(text=by_id[c].text, section=by_id[c].section, chunk_id=c) for c in useful(top_chunks.get(rid, []), by_id)[:3]]),
                explanation=self._explain(job, matched, missing, sem, mode, gated)))
        results.sort(key=lambda c: -c.score)
        results = results[:top_k]
        llm = get_llm()
        embed = None
        if llm.name != "none":
            from .embeddings import embedder
            embed = embedder.embed
        for i, c in enumerate(results):
            for n, e in enumerate(c.evidence, start=1):
                e.cite = f"c{n}"
            if i < 5:  # LLM only for the shortlist (cost/latency); the rest keep the template
                explain(job, c, llm, embed)
        return job, results

    @staticmethod
    def _evidence(r: Resume, skills: list[str], n: int = 3) -> list[Evidence]:
        scored = []
        for line in redact(r.text, r.name).splitlines():  # evidence can reach an LLM, so it's redacted too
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
