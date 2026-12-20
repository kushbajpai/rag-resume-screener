# Stage 4 - Hybrid search & reranking

- **BM25** (`retrieval/bm25.py`, hand-written): TF-IDF with term-frequency saturation and length normalisation. Great at exact tokens (names of tools, acronyms).
- **Dense** is great at paraphrase, weak at rare exact tokens. They fail differently -> combine.
- **RRF** (`retrieval/hybrid.py`): scores from different systems aren't comparable, ranks are. `sum 1/(60+rank)`.
- **Cross-encoder rerank** (`rerank.py`): reads (JD, chunk) *together* - far more accurate than comparing two independent vectors, but too slow for everything, so rerank only the top-N. This is the standard **retrieve-then-rerank** latency/quality trade.
- Measure it: `python -m eval.run` -> `eval/results.md`.
