# Stage 5 - Grounded generation (the "G" in RAG)

1. **Retrieve** evidence chunks (already done: top-3 chunks per candidate, each tagged `c1..c3`).
2. **Augment** the prompt with *only* those snippets + the structured facts (matched / missing skills).
3. **Generate** (optional LLM - `LLM_PROVIDER=openai|anthropic`; default `none` = offline template).
4. **Verify** (`explain/guardrails.py`): every sentence needs a `[cN]` tag, the tag must exist, and the sentence must be semantically close to the cited chunk. Any failure -> reject -> template fallback, and the UI says why.

Why: LLMs hallucinate. In hiring that is not a UX bug, it is a harm. The pattern "constrain -> cite -> verify -> degrade gracefully" is the core of production RAG.
Also: temperature 0, LLM only for top-5 (cost), errors never break the response. Tests use a fake LLM - no network needed.
