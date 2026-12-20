"""Bias probe: identical resumes that differ only in name must get identical scores."""
from app.ingest.pii import redact
from app.pipeline import Pipeline
from app.jd import parse_jd

BODY = "\nSKILLS\npython, docker, aws\n\nEXPERIENCE\n- Built REST API services with FastAPI and PostgreSQL for payments\n"
JD = "Requirements:\n- Python\n- Docker\nNice to have:\n- AWS\n"


def test_name_swap_does_not_change_score():
    for mode in ("tfidf", "bm25"):
        p = Pipeline()
        for name in ("Emily Walker", "Lakisha Washington", "Rohit Sharma", "Mei Zhang"):
            p.add_resume(f"{name}.txt", (name + "\ne@x.com" + BODY).encode())
        _, res = p.screen(JD, mode)
        assert len({c.score for c in res}) == 1, mode


def test_pii_redaction():
    t = redact("Jo Doe\njo@x.com | +1 (555) 123-4567 | https://github.com/jo\nPython", "Jo Doe")
    assert "jo@x.com" not in t and "555" not in t and "github" not in t and "Jo Doe" not in t
