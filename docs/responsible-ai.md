# Responsible AI notes

Resume screening is "high-risk" under the EU AI Act and regulated by e.g. NYC Local Law 144. Design choices:
- **Decision support only**: ranked shortlist + evidence; nothing is auto-rejected. Banner in UI.
- **PII/bias minimisation**: names, emails, phones, links are stripped before indexing (`ingest/pii.py`). A test (`tests/test_responsible_ai.py`) swaps names across identical resumes and asserts identical scores. Blind mode hides names in the UI.
- **Explainability**: score is decomposed (must-have / nice-to-have / semantic) with weights in config; every LLM claim cites a snippet and is verified.
- **Honest limits**: skill taxonomy is lexical; semantic score is relative to the candidate pool; synthetic eval set is small and not a fairness audit. Real use needs adverse-impact analysis on real, consented data.
- **Data handling**: in-memory only; delete endpoints exist; no real resumes are committed.
