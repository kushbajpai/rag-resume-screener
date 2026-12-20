# Stage 2 - Embeddings & vector databases

- **Embedding**: a neural net maps text to a vector (MiniLM: 384 numbers) so that *similar meaning = nearby vectors*. "Built HTTP services backed by a relational DB" lands near "REST API development with SQL" even with zero shared words.
- **Bi-encoder**: query and document are embedded independently -> doc vectors can be precomputed. That is why it scales.
- **Cosine vs dot**: we normalise vectors to length 1, so dot product == cosine similarity.
- **Vector DB (Chroma)**: stores vectors + metadata and answers "k nearest" using an ANN index (HNSW) instead of scanning everything. At 30 resumes it's overkill - the point is the interface (`index` / `search`) is identical to what you'd run at 3M.
- **Limit you will hit**: MiniLM truncates at 256 tokens. A whole resume gets cut off -> Stage 3.

Code: `app/embeddings.py`, `app/retrieval/dense.py`. Try: compare `tfidf` vs `dense_whole` on the ML JD.
