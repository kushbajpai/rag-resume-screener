from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel

from .. import warmup
from ..pipeline import pipeline
from ..retrieval.factory import MODES

router = APIRouter(prefix="/api")
SAMPLES = Path(__file__).resolve().parents[2] / "data" / "samples"


class ScreenRequest(BaseModel):
    jd: str
    mode: str = "tfidf"
    top_k: int = 20
    must: list[str] | None = None
    nice: list[str] | None = None


@router.get("/health")
def health():
    return {"status": "ok", "resumes": len(pipeline.resumes), "models_ready": warmup.state["ready"], "models_error": warmup.state["error"]}


@router.get("/modes")
def modes():
    return {k: v["label"] for k, v in MODES.items()}


@router.get("/resumes")
def list_resumes():
    return [{"id": r.id, "name": r.name, "filename": r.filename, "skills": r.skills, "warnings": r.warnings}
            for r in pipeline.resumes.values()]


@router.post("/resumes")
async def upload(files: list[UploadFile] = File(...)):
    out = []
    for f in files:
        r = pipeline.add_resume(f.filename or "resume.txt", await f.read())
        out.append({"id": r.id, "name": r.name, "warnings": r.warnings})
    return out


@router.delete("/resumes")
def clear():
    pipeline.delete()
    return {"ok": True}


@router.delete("/resumes/{rid}")
def delete(rid: str):
    pipeline.delete(rid)
    return {"ok": True}


@router.post("/samples/load")
def load_samples():
    n = 0
    for p in sorted((SAMPLES / "resumes").glob("*.txt")):
        pipeline.add_resume(p.name, p.read_bytes())
        n += 1
    return {"loaded": n}


@router.get("/samples/jds")
def sample_jds():
    return {p.stem: p.read_text(encoding="utf-8") for p in sorted((SAMPLES / "jds").glob("*.txt"))}


@router.post("/screen")
def screen(req: ScreenRequest):
    if req.mode not in MODES:
        raise HTTPException(400, f"unknown mode {req.mode}")
    if req.mode != "tfidf" and not warmup.state["ready"]:
        raise HTTPException(503, warmup.state["error"] or "AI models are still warming up (first start takes a while) - try again shortly, or use TF-IDF now.")
    if not req.jd.strip():
        raise HTTPException(400, "job description is empty")
    job, results = pipeline.screen(req.jd, req.mode, req.top_k, req.must, req.nice)
    return {"job": job, "results": results}
