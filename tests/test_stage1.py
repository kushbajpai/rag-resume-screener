from fastapi.testclient import TestClient

from app.jd import parse_jd
from app.main import app
from app.retrieval.tfidf import TfidfRetriever, tokenize
from app.core.models import Chunk
from app.skills.extractor import extract_skills


def test_word_boundaries():
    assert "java" not in extract_skills("I love JavaScript")
    assert "javascript" in extract_skills("I love JavaScript")
    assert "c++" in extract_skills("wrote C++ daily")


def test_jd_sections():
    j = parse_jd("Requirements:\n- Python\nNice to have:\n- Docker")
    assert j.must == ["python"] and j.nice == ["docker"]


def test_tfidf_ranks_relevant_first():
    r = TfidfRetriever()
    r.index([Chunk(id="a", resume_id="a", text="python pytorch llm rag"), Chunk(id="b", resume_id="b", text="react css html")])
    hits = r.search("python llm")
    assert hits[0].resume_id == "a" and hits[0].score > hits[1].score


def test_tokenize_drops_stopwords():
    assert "the" not in tokenize("the quick fox")


def test_api_end_to_end():
    c = TestClient(app)
    c.delete("/api/resumes")
    assert c.post("/api/samples/load").json()["loaded"] == 30
    jd = c.get("/api/samples/jds").json()["ml_engineer"]
    res = c.post("/api/screen", json={"jd": jd, "mode": "tfidf"}).json()["results"]
    assert len(res) == 20
    assert res[0]["score"] >= res[-1]["score"]
    c.delete("/api/resumes")
