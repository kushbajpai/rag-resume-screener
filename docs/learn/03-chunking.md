# Stage 3 - Chunking

Retrieval can only find what you cut. Options in `app/ingest/chunker.py`:
- **whole document** - diluted, truncated by the embedder.
- **fixed windows (+ overlap)** - generic, may cut mid-thought.
- **structure-aware (what we use)** - split on resume sections, one chunk per bullet, prefix the section name. Each chunk becomes a *citable unit*: `chunk_id` + section travel with every hit so the UI/LLM can point at the exact evidence.

**Roll-up**: chunks score, resumes are ranked. `resume = best chunk + 0.3 * mean(top-3)` - one lucky bullet isn't enough; breadth counts (`pipeline.rollup`).
