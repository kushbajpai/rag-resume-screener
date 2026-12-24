"""MCP server, driven by a real MCP client: in memory for behaviour, over stdio for the launch path."""
import sys
from pathlib import Path

import anyio
import pytest
from mcp import Client, StdioServerParameters

from app import warmup
from app.mcp_server import build_server
from app.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
JD = "Requirements:\n- Python\n- Docker\nNice to have:\n- AWS\n"
RESUME = ("Jane Roe\njane@x.com | +1 (555) 123-4567\n\nSKILLS\npython, docker\n\nEXPERIENCE\n"
          "- Jane Roe built Python services and shipped them with Docker, contact jane@x.com\n")


@pytest.fixture(autouse=True)
def models_not_loaded(monkeypatch):
    monkeypatch.setitem(warmup.state, "ready", False)
    monkeypatch.setitem(warmup.state, "error", None)


@pytest.fixture
def folder(tmp_path):
    d = tmp_path / "resumes"
    d.mkdir()
    (d / "Jane_Roe.txt").write_text(RESUME)
    (d / "notes.csv").write_text("ignored")
    return d


def session(server, steps):
    """Run an async `steps(call, client)` against the server. call() returns structured output or raises on tool errors."""
    async def go():
        async with Client(server) as client:
            async def call(tool, **args):
                r = await client.call_tool(tool, args)
                if r.is_error:
                    raise AssertionError(r.content[0].text)
                return r.structured_content
            return await steps(call, client)
    return anyio.run(go)


def test_screening_is_blind_until_revealed(folder):
    async def steps(call, client):
        assert (await call("load_resumes", source="folder"))["loaded"] == 1
        raw = await client.call_tool("screen_candidates", {"job_description": JD})
        cid = raw.structured_content["candidates"][0]["candidate_id"]
        resume = await client.call_tool("read_resume", {"candidate_id": cid})
        for leak in ("Jane", "Roe", "jane@x.com", "555"):
            assert leak not in raw.model_dump_json() and leak not in resume.model_dump_json()
        assert (await call("reveal_candidate", candidate_id=cid))["name"] == "Jane Roe"
    session(build_server(folder), steps)


def test_samples_rank_and_report_fallback_mode():
    jd = (ROOT / "data/samples/jds/ml_engineer.txt").read_text(encoding="utf-8")

    async def steps(call, client):
        assert (await call("load_resumes", source="samples"))["loaded"] == 30
        out = await call("screen_candidates", job_description=jd, top_k=3)
        scores = [c["score"] for c in out["candidates"]]
        assert len(scores) == 3 and scores == sorted(scores, reverse=True)
        assert out["mode_used"] == "bm25" and "keyword-only" in out["note"]
        assert "python" in out["must_have"] and out["candidates"][0]["evidence"][0]["cite"] == "c1"
    session(build_server(), steps)


def test_check_summary_applies_guardrails(folder):
    async def steps(call, client):
        await call("load_resumes", source="folder")
        cid = (await call("screen_candidates", job_description=JD))["candidates"][0]["candidate_id"]
        good = await call("check_summary", candidate_id=cid, summary="Shipped Python services with Docker [c1].")
        assert good["accepted"] and not good["meaning_checked"]
        bad = await call("check_summary", candidate_id=cid, summary="Has a PhD. Led a team [c9].")
        assert not bad["accepted"] and len(bad["problems"]) == 2
    session(build_server(folder), steps)


def test_reloading_replaces_the_pool(folder):
    async def steps(call, client):
        await call("load_resumes", source="folder")
        await call("load_resumes", source="folder")
        assert (await call("screen_candidates", job_description=JD))["pool_size"] == 1
        await call("clear_resumes")
        with pytest.raises(AssertionError, match="load_resumes first"):
            await call("screen_candidates", job_description=JD)
    session(build_server(folder), steps)


def test_symlinks_cannot_escape_the_folder(folder, tmp_path):
    (tmp_path / "secret.txt").write_text("Top Secret\npython docker")
    try:
        (folder / "link.txt").symlink_to(tmp_path / "secret.txt")
    except OSError:
        pytest.skip("Windows needs developer mode to create symlinks")

    async def steps(call, client):
        assert (await call("load_resumes", source="folder"))["loaded"] == 1
    session(build_server(folder), steps)


def test_corrupt_file_is_skipped_without_leaking_its_name(folder):
    (folder / "John_Smith.pdf").write_bytes(b"not a pdf")

    async def steps(call, client):
        r = await client.call_tool("load_resumes", {"source": "folder"})
        assert r.structured_content["loaded"] == 1 and r.structured_content["unreadable"] == 1
        assert "John" not in r.model_dump_json()
    session(build_server(folder), steps)


@pytest.mark.parametrize("args, message", [
    ({"source": "folder"}, "TALENTLENS_RESUME_DIR"),
    ({"source": "/etc"}, "source"),
])
def test_load_errors_tell_the_model_what_to_do(args, message):
    async def steps(call, client):
        with pytest.raises(AssertionError, match=message):
            await call("load_resumes", **args)
    session(build_server(), steps)


def test_explicit_ml_mode_fails_clearly_while_loading(folder):
    async def steps(call, client):
        await call("load_resumes", source="folder")
        with pytest.raises(AssertionError, match="still loading"):
            await call("screen_candidates", job_description=JD, mode="hybrid_rerank")
    session(build_server(folder), steps)


def test_sample_job_resource_and_prompt():
    async def steps(call, client):
        r = await client.read_resource("talentlens://jobs/ml_engineer")
        assert "PyTorch" in r.contents[0].text
        assert [p.name for p in (await client.list_prompts()).prompts] == ["shortlist_candidates"]
    session(build_server(), steps)


def test_stdio_launch_from_another_directory(folder, tmp_path):
    """What Claude Desktop does: spawn the script from an unrelated cwd and talk over stdin/stdout."""
    params = StdioServerParameters(command=sys.executable, args=[str(ROOT / "run_mcp.py")], cwd=str(tmp_path),
                                   env={"TALENTLENS_RESUME_DIR": str(folder)})

    async def steps(call, client):
        names = {t.name for t in (await client.list_tools()).tools}
        assert names == {"load_resumes", "screen_candidates", "check_summary", "read_resume", "reveal_candidate", "clear_resumes"}
        await call("load_resumes", source="folder")
        assert (await call("screen_candidates", job_description=JD, mode="bm25"))["candidates"][0]["score"] > 0
    session(params, steps)


def test_keyword_mode_evidence_is_redacted():
    p = Pipeline()
    p.add_resume("Jane_Roe.txt", RESUME.encode())
    _, res = p.screen(JD, "tfidf")
    assert res[0].evidence and all("jane@x.com" not in e.text for e in res[0].evidence)
