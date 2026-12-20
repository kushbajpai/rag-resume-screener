# TalentLens - RAG Resume Screener

An evidence-first resume screening system, built **stage by stage** to learn (and show) applied-AI architecture:
retrieval, embeddings, vector DBs, hybrid search, reranking, grounded generation, evaluation and responsible AI.

> Work in progress - each stage is a tagged commit. Read the history to see the system evolve.

| Stage | What | Status |
|---|---|---|
| 1 | Keyword baseline (hand-written TF-IDF), skill extraction, API, UI | done |
| 2 | Dense embeddings + Chroma vector DB | next |
| 3 | Section-aware chunking | planned |
| 4 | BM25 + RRF hybrid + cross-encoder rerank | planned |
| 5 | Grounded explanations with citations & guardrails | planned |
| 6 | Evaluation (P@k, nDCG, ablations), Docker, CI | planned |

## Quickstart
```powershell
pip install -r requirements.txt
python -m uvicorn app.main:app --port 8000
# open http://localhost:8000 -> Load sample resumes -> pick a JD -> Screen
python -m pytest -q
```
No API keys needed; everything runs locally. All data is synthetic (`scripts/make_samples.py`).

Learning notes per stage: [`docs/learn/`](docs/learn). Design rationale: [`docs/architecture.md`](docs/architecture.md).

## Responsible AI
Decision support only - never auto-reject. Scores are decomposed and cite evidence; blind mode hides names.
