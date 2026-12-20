## Local-LLM grounding pass rate (6 explanations/model, CPU)

| Model | Accepted (grounded) | Pass rate | s / explanation | Rejection reasons |
|---|---|---|---|---|
| llama3.1 | 4/6 | 67% | 81 | guardrail:2, unsupported:2 |
| phi3 | 0/6 | 0% | 45 | guardrail:6, uncited:6 |
