# ADR 1: Offline-first, raw SDKs, hand-written baselines
**Decision:** default run needs no API key (MiniLM + template explainer). TF-IDF and BM25 are implemented by hand; LLM calls use raw OpenAI/Anthropic SDKs, no LangChain.
**Why:** reproducible demos, zero cost, and the mechanics stay visible for learning/reviewers. **Trade-off:** less ecosystem glue; swap-in is easy behind the `Retriever` / `LLMClient` protocols.
