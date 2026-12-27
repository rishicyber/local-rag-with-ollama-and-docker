import math
import os
import re
from collections import Counter
from typing import Any, Literal
from uuid import UUID

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from prometheus_fastapi_instrumentator import Instrumentator


app = FastAPI(title="Reranking Service", version="1.0.0")
Instrumentator().instrument(app).expose(app)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=400, content={
        "schema_version": "1.0",
        "code": "VALIDATION_ERROR",
        "message": "Request validation failed",
        "retryable": False,
        "details": {"errors": exc.errors(include_input=False)},
    })


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)


class ChunkMetadata(ContractModel):
    document_id: UUID
    filename: str
    chunk_id: UUID
    chunk_index: int = Field(ge=0)
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    section: str | None = None
    sha256: str | None = None


class Chunk(ContractModel):
    chunk_id: UUID
    document_id: UUID
    text: str = Field(min_length=1)
    metadata: ChunkMetadata


class RetrieveCandidate(ContractModel):
    chunk: Chunk
    score: float
    vector_score: float | None = None
    keyword_score: float | None = None


class RerankRequest(ContractModel):
    schema_version: Literal["1.0"] = "1.0"
    request_id: UUID
    question: str = Field(min_length=1, max_length=10000)
    candidates: list[RetrieveCandidate] = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=100)
    model: str | None = Field(default=None, max_length=255)


class RerankResult(ContractModel):
    schema_version: Literal["1.0"] = "1.0"
    request_id: UUID
    candidates: list[RetrieveCandidate] = Field(default_factory=list)
    model: str = Field(min_length=1, max_length=255)


RERANKING_MODEL = (os.getenv("RERANKING_MODEL") or "lexical-v1")[:255]


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def cosine(left: Counter[str], right: Counter[str]) -> float:
    terms = set(left) & set(right)
    dot = sum(left[t] * right[t] for t in terms)
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    return dot / (left_norm * right_norm) if left_norm and right_norm else 0.0


def rerank_score(question: str, text: str, original_score: float) -> float:
    question_terms = set(tokenize(question))
    text_terms = set(tokenize(text))
    lexical_cosine = cosine(Counter(tokenize(question)), Counter(tokenize(text)))
    coverage = len(question_terms & text_terms) / len(question_terms) if question_terms else 0.0
    phrase_boost = 0.15 if question.lower().strip() and question.lower().strip() in text.lower() else 0.0
    original = max(0.0, min(1.0, (original_score + 1.0) / 2.0 if original_score < 0 or original_score > 1 else original_score))
    return 0.65 * lexical_cosine + 0.20 * coverage + 0.10 * original + phrase_boost


@app.get("/health")
def health():
    return {"status": "ok", "service": "reranking"}


@app.post("/v1/rerank")
def rerank(request: RerankRequest):
    reranked: list[RetrieveCandidate] = []
    for candidate in request.candidates:
        candidate.score = rerank_score(request.question, candidate.chunk.text, candidate.score)
        reranked.append(candidate)
    reranked.sort(key=lambda candidate: candidate.score, reverse=True)
    model = request.model or RERANKING_MODEL
    return RerankResult(
        request_id=request.request_id,
        candidates=reranked[:request.top_k],
        model=model,
    )
