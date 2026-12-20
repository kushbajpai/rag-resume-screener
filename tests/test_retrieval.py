import pytest

from app.core.models import Chunk, Hit
from app.ingest.chunker import chunk_resume
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.hybrid import rrf
from eval.metrics import mrr, ndcg_at_k, precision_at_k

RESUME = "Jo Doe\n\nSKILLS\npython, sql\n\nEXPERIENCE\nAcme\n- Built a RAG pipeline for documents\n- Led a team of five engineers\n"


def test_section_chunks_are_cited_by_section():
    cs = chunk_resume("r1", RESUME, "section")
    assert any(c.section == "Experience" and "RAG" in c.text for c in cs)
    assert len({c.id for c in cs}) == len(cs)


def test_whole_chunking_single_chunk():
    assert len(chunk_resume("r1", RESUME, "whole")) == 1


def test_bm25_prefers_matching_chunk():
    r = BM25Retriever()
    r.index([Chunk(id="a", resume_id="a", text="python rag embeddings"), Chunk(id="b", resume_id="b", text="css html layout")])
    assert r.search("rag python")[0].chunk_id == "a"


def test_rrf_rewards_agreement():
    a = [Hit(chunk_id="x", resume_id="x", score=9), Hit(chunk_id="y", resume_id="y", score=8)]
    b = [Hit(chunk_id="y", resume_id="y", score=.9), Hit(chunk_id="z", resume_id="z", score=.5)]
    assert rrf([a, b])[0].chunk_id == "y"  # appears in both lists


def test_metrics():
    assert precision_at_k([2, 0, 2, 0, 0], 5) == 0.4
    assert ndcg_at_k([2, 1, 0], 3) == pytest.approx(1.0)
    assert mrr([0, 0, 2]) == pytest.approx(1 / 3)


@pytest.mark.slow
def test_dense_matches_meaning_not_spelling():
    from app.retrieval.dense import DenseRetriever
    r = DenseRetriever()
    r.index([Chunk(id="a", resume_id="a", text="Built HTTP services that clients call, backed by a relational database"),
             Chunk(id="b", resume_id="b", text="Painted landscapes in oil and exhibited at galleries")])
    assert r.search("REST API development with SQL")[0].chunk_id == "a"
