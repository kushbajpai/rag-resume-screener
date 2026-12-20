# Architecture

```
upload -> parse -> skills + chunks -> Retriever(index) --+
JD -> parse (must/nice) -> Retriever(search) -> hits ----+-> score (must, nice, semantic, gate) -> explain -> UI
```
Key boundary: `Retriever` protocol (`app/retrieval/base.py`). `pipeline.py` only knows interfaces;
`retrieval/factory.py` is the single switch. Scoring weights are config, not code.
