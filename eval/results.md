## Ablation (5 JDs x 30 synthetic resumes)

| Retriever | P@5 | nDCG@10 | MRR | ms/query |
|---|---|---|---|---|
| 1 · TF-IDF keyword baseline | 0.60 | 0.82 | 1.00 | 554 |
| 2 · Dense embeddings (whole resume) | 0.68 | 0.86 | 1.00 | 975 |
| 3 · Dense + section chunks | 0.72 | 0.87 | 1.00 | 1673 |
| 4a · BM25 + section chunks | 0.60 | 0.78 | 1.00 | 33 |
| 4b · Hybrid BM25+Dense (RRF) | 0.72 | 0.86 | 1.00 | 737 |
| 4c · Hybrid + cross-encoder rerank | 0.80 | 0.91 | 1.00 | 2390 |
