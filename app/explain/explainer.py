"""Grounded explanations: retrieve evidence -> prompt LLM with ONLY that evidence -> verify -> else fall back."""
from ..core.models import CandidateResult, JobSpec
from ..llm.providers import LLMClient, NullClient
from .guardrails import validate

SYSTEM = """You assist a recruiter. Write at most 3 short sentences on how well the candidate fits the role.
Use ONLY the numbered evidence snippets. End EVERY sentence with the citation tag of its supporting snippet, e.g. [c1].
Never infer skills, seniority, age, gender or background that is not written in a snippet.
Describe only what the snippets show. Do NOT mention missing or absent skills (that is reported separately). No preamble, no lists - just the sentences."""


def build_prompt(job: JobSpec, c: CandidateResult) -> str:
    ev = "\n".join(f"[{e.cite}] {e.text}" for e in c.evidence)
    return (f"Required skills: {', '.join(job.must)}\nNice-to-have: {', '.join(job.nice)}\n"
            f"Skills found: {', '.join(c.matched)}\nSkills not evidenced: {', '.join(c.missing)}\n\nEvidence:\n{ev}")


def explain(job: JobSpec, c: CandidateResult, llm: LLMClient, embed=None) -> CandidateResult:
    """Mutates c.explanation/source. Template text (already set) is the safe fallback."""
    c.explanation_source = "template"
    if isinstance(llm, NullClient) or not c.evidence:
        return c
    try:
        text = llm.complete(SYSTEM, build_prompt(job, c)).strip()
    except Exception as e:  # network, auth, rate limit...
        c.explanation_source = f"template (llm error: {type(e).__name__})"
        return c
    ok, problems = validate(text, c.evidence, embed)
    if ok:
        gap = f" Not evidenced in the resume: {', '.join(c.missing)}." if c.missing else ""  # deterministic, not LLM-written
        c.explanation, c.explanation_source = text + gap, f"llm:{llm.name}"
    else:
        c.explanation_source = "template (llm answer rejected by guardrails)"
        c.guardrail_notes = problems
    return c
