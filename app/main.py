from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from contextlib import asynccontextmanager

from . import warmup
from .api.routes import router

@asynccontextmanager
async def lifespan(_):
    warmup.start()
    yield


app = FastAPI(title="RAG Resume Screener", version="1.0.0", lifespan=lifespan)
app.include_router(router)
app.mount("/", StaticFiles(directory=Path(__file__).resolve().parents[1] / "web", html=True), name="web")
