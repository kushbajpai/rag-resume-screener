"""Typed domain objects. Everything the pipeline passes around is defined here."""
from pydantic import BaseModel, Field


class Resume(BaseModel):
    id: str
    name: str
    filename: str
    text: str
    skills: list[str] = []
    warnings: list[str] = []


class Chunk(BaseModel):
    id: str
    resume_id: str
    text: str
    section: str = ""


class JobSpec(BaseModel):
    text: str
    must: list[str] = []
    nice: list[str] = []


class Hit(BaseModel):
    chunk_id: str
    resume_id: str
    score: float


class Evidence(BaseModel):
    text: str
    section: str = ""
    chunk_id: str = ""
    cite: str = ""


class CandidateResult(BaseModel):
    resume_id: str
    name: str
    score: float = Field(description="0-100 final score")
    breakdown: dict[str, float]
    matched: list[str]
    missing: list[str]
    nice_matched: list[str] = []
    evidence: list[Evidence] = []
    explanation: str = ""
    gated: bool = False
    explanation_source: str = "template"
    guardrail_notes: list[str] = []
