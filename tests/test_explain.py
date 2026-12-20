from app.core.models import CandidateResult, Evidence, JobSpec
from app.explain.explainer import explain
from app.explain.guardrails import validate

EV = [Evidence(text="Built a RAG pipeline with embeddings", cite="c1"), Evidence(text="Led a team of five", cite="c2")]


def cand():
    return CandidateResult(resume_id="r", name="X", score=80, breakdown={}, matched=["rag"], missing=["aws"],
                           evidence=[e.model_copy() for e in EV], explanation="template text")


class Fake:
    name = "fake"

    def __init__(self, out): self.out = out
    def complete(self, system, user): return self.out


def test_uncited_claim_rejected():
    ok, why = validate("Strong RAG experience.", EV)
    assert not ok and "uncited" in why[0]


def test_unknown_citation_rejected():
    assert not validate("Strong RAG experience [c9].", EV)[0]


def test_valid_answer_accepted():
    assert validate("Built a RAG pipeline [c1]. Led a team [c2].", EV)[0]


def test_fallback_to_template_on_hallucination():
    c = explain(JobSpec(text="", must=["rag"]), cand(), Fake("Has a PhD from MIT."))
    assert c.explanation == "template text" and "rejected" in c.explanation_source


def test_llm_answer_used_when_grounded():
    c = explain(JobSpec(text="", must=["rag"]), cand(), Fake("Built a RAG pipeline [c1]."))
    assert "[c1]." in c.explanation and "Not evidenced in the resume: aws" in c.explanation and c.explanation_source == "llm:fake"


def test_llm_error_falls_back():
    class Boom(Fake):
        def complete(self, s, u): raise TimeoutError
    c = explain(JobSpec(text="", must=[]), cand(), Boom(""))
    assert c.explanation == "template text"


def test_ollama_provider_selected(monkeypatch):
    from app.llm.providers import get_llm
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    assert get_llm().name == "ollama"


def test_unknown_provider_degrades_to_null():
    from app.llm.providers import get_llm
    assert get_llm("bogus").name == "none"
