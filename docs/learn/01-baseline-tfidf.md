# Stage 1 - The keyword baseline (TF-IDF)

**Goal:** build the dumbest thing that works, so every later stage has a number to beat.

## Concepts
- **Tokenization / stopwords** - split text into terms, drop filler ("the", "and"). See `app/retrieval/tfidf.py`.
- **TF-IDF** - a term matters if it is frequent *in this document* (TF) but rare *across documents* (IDF).
  `idf = ln((1+N)/(1+df)) + 1`. Rare words like "pytorch" carry more signal than "experience".
- **Vector space + cosine similarity** - each document becomes a vector; L2-normalise it and a dot product *is* cosine similarity (angle between vectors, ignoring length).
- **Skill extraction** - a taxonomy with synonyms and word-boundary regex (`java` must not match `javascript`).
- **Hybrid scoring** - `score = 0.45*must_have + 0.15*nice_to_have + 0.40*semantic`, plus a gate: <50% must-haves caps the score at 40. Weights live in `config.py` because a recruiter must see *how* a number was made.

## The interface that makes the rest of the project easy
`Retriever.index(chunks)` / `.search(query, k)` - every later stage is one more class behind `retrieval/factory.py`.

## What breaks (on purpose)
Half the synthetic resumes are *narrative*: "Designed a system that lets users ask questions over a huge pile of documents..." instead of "RAG". TF-IDF cannot match meaning, only spelling. Run the ML-engineer JD and notice the narrative ML resumes rank below the literal ones - **that gap is what Stage 2 closes.**

## Try it
`python -m uvicorn app.main:app` -> Load samples -> pick *machine learning engineer* JD.
Exercise: change `w_semantic` in `config.py` and watch the ranking move.
