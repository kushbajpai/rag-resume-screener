# TalentLens - RAG Resume Screener

> Evidence-first resume screening, built stage by stage to demonstrate **applied-AI engineering & architecture**:
> retrieval, embeddings, vector DB, chunking, hybrid search, reranking, grounded generation with guardrails,
> evaluation, and responsible AI. Runs **fully offline** (no API key); optionally plug in OpenAI/Anthropic.

![TalentLens demo: load sample resumes, pick a job description, and get a ranked shortlist where every score cites resume evidence](docs/demo.gif)

**Live demo:** [Hugging Face Space](https://huggingface.co/spaces/kushbajpai/talentlens-resume-screener) (app: https://kushbajpai-talentlens-resume-screener.static.hf.space) | [Claude artifact](https://claude.ai/artifact/A9qatjDCoSYqeUMAnBizSw). Both are single-file browser demos (keyword retrievers only, nothing uploaded), built by `python scripts/build_demo.py` into `demo/index.html`. The full pipeline (embeddings, reranking, LLM guardrails) runs locally - see Quickstart.

## Why it's interesting
- **Measured, not vibes** - every architectural step is justified by an ablation on a labelled set.
- **Grounded** - explanations cite resume snippets `[c1]`; a guardrail rejects any uncited/unsupported LLM claim and falls back to a template.
- **Responsible** - PII stripped before indexing, name-swap bias test, blind mode, decision-support framing.
- **Usable from Claude** - an MCP server exposes the pipeline as tools, blind by default.
- **Swappable** - `Retriever` and `LLMClient` protocols; one factory switches implementations.

## Architecture
```mermaid
flowchart LR
  U[Upload PDF/DOCX/TXT] --> P[Parse + PII redact] --> C[Section chunker]
  C --> B[BM25] & D[Dense MiniLM + Chroma]
  J[Job description] --> JP[Parse must / nice skills]
  B & D --> R[RRF fusion] --> X[Cross-encoder rerank]
  X --> S[Score: must-have + nice + semantic, gated]
  JP --> S --> E[Grounded explainer] --> G{Guardrails}
  G -- pass --> UI
  G -- fail --> T[Template fallback] --> UI
```

## Ablation (5 JDs x 30 synthetic resumes, graded labels)
| Retriever | P@5 | nDCG@10 | MRR | ms/query |
|---|---|---|---|---|
| 1 · TF-IDF keyword baseline | 0.60 | 0.82 | 1.00 | 554 |
| 2 · Dense embeddings (whole resume) | 0.68 | 0.86 | 1.00 | 975 |
| 3 · Dense + section chunks | 0.72 | 0.87 | 1.00 | 1673 |
| 4a · BM25 + section chunks | 0.60 | 0.78 | 1.00 | 33 |
| 4b · Hybrid BM25+Dense (RRF) | 0.72 | 0.86 | 1.00 | 737 |
| 4c · Hybrid + cross-encoder rerank | 0.80 | 0.91 | 1.00 | 2390 |

Half the resumes are written as paraphrased prose ("lets users ask questions over a pile of documents") instead of keywords - keyword search misses them, semantic retrieval finds them. Reproduce: `python -m eval.run`.
Latency includes per-request re-indexing (demo scale), not a tuned production number.

## Local LLM grounding (Ollama)
Does a local model produce explanations that pass the citation guardrails? (6 explanations per model, CPU only, tiny sample - directional, not a benchmark.) Reproduce: `python -m eval.llm_eval llama3.1 phi3`.

| Model | Accepted (grounded) | Pass rate | s / explanation | Rejection reasons |
|---|---|---|---|---|
| llama3.1 | 4/6 | 67% | 81 | guardrail:2, unsupported:2 |
| phi3 | 0/6 | 0% | 45 | guardrail:6, uncited:6 |

Takeaway: llama3.1 mostly cites correctly; phi3 never cites, so every answer falls back to the template. Without the guardrails those uncited answers would have reached the recruiter.

## Quickstart
```powershell
pip install -r requirements.txt
python -m uvicorn app.main:app --port 8000     # http://localhost:8000
python -m pytest -q -m "not slow"
python -m eval.run
```
First start loads ML models in the background (the UI shows a "warming up" pill). Docker: `docker build -t talentlens . && docker run -p 8000:8000 talentlens`.
Optional LLM explanations: `LLM_PROVIDER=ollama` (local, private: install Ollama, `ollama pull qwen2.5:7b`) or `openai|anthropic` with an API key. Guardrails reject uncited answers and fall back to the template.

## Use it from Claude (MCP)
`run_mcp.py` is an [MCP](https://modelcontextprotocol.io) server, so Claude and other AI apps can screen a resume folder and cite the evidence. Screening is blind by default (ids, not names), the model can't choose which files are read, and `check_summary` runs the model's own summary through the citation guardrails.
```powershell
claude mcp add --transport stdio talentlens -- python C:\path\to\rag-resume-screener\run_mcp.py
```
Then ask: *"Load the TalentLens samples and shortlist three people for an ML engineer who knows RAG and AWS."* Your own folder, Claude Desktop setup and design notes: [docs/mcp.md](docs/mcp.md).

## Learn along - one note per stage (git tags v0.1 ... v1.0)
| Tag | Stage | Notes |
|---|---|---|
| v0.1 | TF-IDF baseline, skills, API, UI | [01](docs/learn/01-baseline-tfidf.md) |
| v0.2 | Dense embeddings + Chroma | [02](docs/learn/02-embeddings-vector-db.md) |
| v0.3 | Section-aware chunking | [03](docs/learn/03-chunking.md) |
| v0.4 | BM25, RRF hybrid, rerank, eval | [04](docs/learn/04-hybrid-and-rerank.md) |
| v0.5 | Grounded generation + guardrails | [05](docs/learn/05-grounded-generation.md) |
| v1.0 | PII/bias, Docker, CI, docs | [responsible-ai](docs/responsible-ai.md), [ADR](docs/adr) |

## Honest limitations
Synthetic data only; skill taxonomy is lexical; in-memory store; small eval set is not a fairness audit. See [docs/responsible-ai.md](docs/responsible-ai.md).

## Roadmap
Persistent Chroma store, OCR for scanned PDFs, LLM-based JD parsing, feedback loop from recruiter overrides, larger eval with adverse-impact analysis.
