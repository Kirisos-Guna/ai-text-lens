"""FastAPI server used by the AI Text Lens Chrome extension.

Run:  uvicorn app:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from detector import ADAPTER, CLASSIFIER_WEIGHT, DEVICE, USE_STATS, Detector

MAX_PARAGRAPHS = 64
MAX_CHARS = 5000
MIN_WORDS = 12

detector: Detector | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global detector
    detector = Detector()
    yield


app = FastAPI(title="AI Text Lens API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^chrome-extension://.*$|^http://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class DetectRequest(BaseModel):
    paragraphs: list[str] = Field(..., description="Paragraphs to score")
    sentence_level: bool = False


class DetectResponse(BaseModel):
    results: list[dict | None]
    elapsed_ms: float


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok" if detector else "loading",
        "adapter": ADAPTER,
        "device": DEVICE,
        "stats_signal": USE_STATS,
        "classifier_weight": CLASSIFIER_WEIGHT,
    }


@app.post("/detect", response_model=DetectResponse)
def detect(req: DetectRequest) -> DetectResponse:
    if detector is None:
        raise HTTPException(503, "Model is still loading")
    if len(req.paragraphs) > MAX_PARAGRAPHS:
        raise HTTPException(413, f"At most {MAX_PARAGRAPHS} paragraphs per request")

    start = time.perf_counter()
    cleaned = [" ".join(p.split())[:MAX_CHARS] for p in req.paragraphs]
    # Very short text cannot be judged reliably: return null for it.
    idx = [i for i, p in enumerate(cleaned) if len(p.split()) >= MIN_WORDS]
    scored = detector.detect([cleaned[i] for i in idx], req.sentence_level) if idx else []

    results: list[dict | None] = [None] * len(cleaned)
    for i, r in zip(idx, scored):
        results[i] = r
    return DetectResponse(results=results, elapsed_ms=round((time.perf_counter() - start) * 1000, 1))
