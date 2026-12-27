import math
import os
import re
from collections import Counter
from typing import Any, Literal
from uuid import UUID

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from prometheus_fastapi_instrumentator import Instrumentator


app = FastAPI(title="Retrieval Service", version="1.0.0")
Instrumentator().instrument(app).expose(app)


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)


class RetrieveRequest(ContractModel):
    schema_version: Literal["1.0"] = "1.0"
    request_id: UUID
    question: str = Field(min_length=1, max_length=10000)
    filters: dict[str, Any] = Field(default_factory=dict)
    top_k: int = Field(default=20, ge=1, le=200)
    hybrid_alpha: float = Field(default=0.5, ge=0.0, le=1.0)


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


class RetrieveResult(ContractModel):
    schema_version: Literal["1.0"] = "1.0"
    request_id: UUID
    candidates: list[RetrieveCandidate] = Field(default_factory=list)


class ServiceError(Exception):
    def __init__(self, status: int, code: str, message: str, retryable: bool = False, details: dict[str, Any] | None = None):
        self.status = status
        self.body = {
            "schema_version": "1.0",
            "code": code,
            "message": message,
            "retryable": retryable,
            "details": details or {},
        }


@app.exception_handler(ServiceError)
async def service_error_handler(request: Request, exc: ServiceError):
    return JSONResponse(status_code=exc.status, content=exc.body)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=400, content={
        "schema_version": "1.0",
        "code": "VALIDATION_ERROR",
        "message": "Request validation failed",
        "retryable": False,
        "details": {"errors": exc.errors(include_input=False)},
    })


QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333").rstrip("/")
EMBEDDING_SERVICE_URL = os.getenv("EMBEDDING_SERVICE_URL", "http://embedding-service:8000").rstrip("/")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "documents")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL") or None
EMBEDDING_DIMENSIONS = int(os.getenv("EMBEDDING_DIMENSIONS", "0") or "0")
REQUEST_TIMEOUT = float(os.getenv("RETRIEVAL_TIMEOUT_SECONDS", "30"))
QDRANT_TIMEOUT = float(os.getenv("QDRANT_TIMEOUT_SECONDS", "15"))
KEYWORD_POOL_LIMIT = int(os.getenv("KEYWORD_POOL_LIMIT", "500"))


def qdrant_headers() -> dict[str, str]:
    return {"api-key": QDRANT_API_KEY} if QDRANT_API_KEY else {}


def build_filter(filters: dict[str, Any]) -> dict[str, Any] | None:
    if not filters:
        return None
    conditions: list[dict[str, Any]] = []
    for field, expression in filters.items():
        if isinstance(expression, dict):
            if "in" in expression:
                conditions.append({"key": field, "match": {"any": expression["in"]}})
            elif "eq" in expression:
                conditions.append({"key": field, "match": {"value": expression["eq"]}})
            elif "not_eq" in expression or "neq" in expression:
                conditions.append({"key": field, "match": {"except": [expression.get("not_eq", expression.get("neq"))]}})
            else:
                allowed = {key: expression[key] for key in ("gte", "gt", "lte", "lt") if key in expression}
                if allowed:
                    conditions.append({"key": field, "range": allowed})
                elif "match" in expression:
                    conditions.append({"key": field, "match": expression["match"]})
        elif isinstance(expression, list):
            conditions.append({"key": field, "match": {"any": expression}})
        else:
            conditions.append({"key": field, "match": {"value": expression}})
    return {"must": conditions}


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def keyword_scores(query: str, texts: list[str]) -> dict[int, float]:
    query_terms = Counter(tokenize(query))
    doc_terms = [Counter(tokenize(text)) for text in texts]
    n = len(texts)
    scores: dict[int, float] = {}
    for index, terms in enumerate(doc_terms):
        length = sum(terms.values())
        avg_length = (sum(sum(t.values()) for t in doc_terms) / n) if n else 1.0
        score = 0.0
        for term, query_count in query_terms.items():
            df = sum(1 for t in doc_terms if term in t)
            if df == 0:
                continue
            idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
            frequency = terms.get(term, 0)
            if frequency:
                denominator = frequency + 1.2 * (1 - 0.75 + 0.75 * length / max(avg_length, 1.0))
                score += idf * ((frequency * (1.2 + 1)) / max(denominator, 0.0001)) * min(query_count, 3)
            else:
                continue
        phrase = query.lower().strip()
        if phrase and phrase in texts[index].lower():
            score += 1.0
        scores[index] = score
    if not scores:
        return {}
    maximum = max(scores.values())
    return {index: (score / maximum if maximum > 0 else 0.0) for index, score in scores.items()}


def candidate_identity(payload: dict[str, Any], point_id: Any = None) -> str:
    chunk_id = payload.get("chunk_id")
    if chunk_id:
        return str(chunk_id)
    document_id = payload.get("document_id", "")
    chunk_index = payload.get("chunk_index", "")
    return f"{document_id}:{chunk_index}:{point_id}"


def candidate_from_payload(payload: dict[str, Any], vector_score: float | None = None) -> RetrieveCandidate | None:
    try:
        metadata = {
            "document_id": payload["document_id"],
            "filename": payload["filename"],
            "chunk_id": payload["chunk_id"],
            "chunk_index": payload["chunk_index"],
            "page_start": payload.get("page_start"),
            "page_end": payload.get("page_end"),
            "section": payload.get("section"),
            "sha256": payload.get("sha256"),
        }
        chunk = Chunk(
            chunk_id=payload["chunk_id"],
            document_id=payload["document_id"],
            text=payload["text"],
            metadata=metadata,
        )
        return RetrieveCandidate(chunk=chunk, score=0.0, vector_score=vector_score)
    except (KeyError, ValueError, TypeError):
        return None


@app.get("/health")
def health():
    return {"status": "ok", "service": "retrieval"}


@app.post("/v1/retrieve")
async def retrieve(request: RetrieveRequest):
    embed_payload = {
        "schema_version": "1.0",
        "request_id": str(request.request_id),
        "input_type": "query",
        "inputs": [request.question],
    }
    if EMBEDDING_MODEL:
        embed_payload["model"] = EMBEDDING_MODEL

    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            response = await client.post(f"{EMBEDDING_SERVICE_URL}/v1/embed", json=embed_payload)
    except httpx.TimeoutException as exc:
        raise ServiceError(504, "EMBEDDING_TIMEOUT", "Embedding service timed out", retryable=True) from exc
    except httpx.RequestError as exc:
        raise ServiceError(502, "EMBEDDING_UNAVAILABLE", f"Could not reach embedding service: {exc}", retryable=True) from exc

    if response.status_code >= 400:
        raise ServiceError(502, "EMBEDDING_ERROR", f"Embedding service returned HTTP {response.status_code}", retryable=response.status_code >= 500,
                            details={"upstream": response.text[:4096]})
    try:
        embedding_body = response.json()
        embedding = embedding_body["embeddings"][0]
        dimensions = embedding_body.get("dimensions", len(embedding))
        embedding_request_id = embedding_body.get("request_id")
        if embedding_request_id is not None and UUID(str(embedding_request_id)) != request.request_id:
            raise ServiceError(
                502,
                "EMBEDDING_REQUEST_ID_MISMATCH",
                "Embedding service returned a different request_id.",
            )
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise ServiceError(502, "INVALID_EMBEDDING_RESPONSE", "Embedding service returned no valid query embedding") from exc
    if not embedding or not all(isinstance(value, (int, float)) for value in embedding):
        raise ServiceError(502, "INVALID_EMBEDDING_RESPONSE", "Embedding service returned an invalid query vector")
    if not all(math.isfinite(float(value)) for value in embedding):
        raise ServiceError(502, "INVALID_EMBEDDING_RESPONSE", "Embedding service returned a non-finite query vector")
    if EMBEDDING_DIMENSIONS and dimensions != EMBEDDING_DIMENSIONS:
        raise ServiceError(502, "EMBEDDING_DIMENSION_MISMATCH",
                            f"Embedding dimensions {dimensions} do not match configured {EMBEDDING_DIMENSIONS}")
    if len(embedding) != dimensions:
        raise ServiceError(502, "EMBEDDING_DIMENSION_MISMATCH", "Embedding dimensions field does not match the vector length")

    qdrant_filter = build_filter(request.filters)
    search_body: dict[str, Any] = {
        "vector": embedding,
        "limit": max(request.top_k * 4, 20),
        "with_payload": True,
        "with_vector": False,
    }
    if qdrant_filter:
        search_body["filter"] = qdrant_filter

    try:
        async with httpx.AsyncClient(timeout=QDRANT_TIMEOUT, headers=qdrant_headers()) as client:
            search_response = await client.post(
                f"{QDRANT_URL}/collections/{QDRANT_COLLECTION}/points/search",
                json=search_body,
            )
            scroll_response = await client.post(
                f"{QDRANT_URL}/collections/{QDRANT_COLLECTION}/points/scroll",
                json={
                    "filter": qdrant_filter,
                    "limit": KEYWORD_POOL_LIMIT,
                    "with_payload": True,
                    "with_vector": False,
                } if qdrant_filter else {
                    "limit": KEYWORD_POOL_LIMIT,
                    "with_payload": True,
                    "with_vector": False,
                },
            )
    except httpx.TimeoutException as exc:
        raise ServiceError(504, "QDRANT_TIMEOUT", "Qdrant timed out", retryable=True) from exc
    except httpx.RequestError as exc:
        raise ServiceError(502, "QDRANT_UNAVAILABLE", f"Could not reach Qdrant: {exc}", retryable=True) from exc

    if search_response.status_code >= 400:
        raise ServiceError(502, "QDRANT_ERROR", f"Qdrant search returned HTTP {search_response.status_code}", retryable=search_response.status_code >= 500,
                            details={"upstream": search_response.text[:4096]})
    if scroll_response.status_code >= 400:
        raise ServiceError(502, "QDRANT_ERROR", f"Qdrant scroll returned HTTP {scroll_response.status_code}", retryable=scroll_response.status_code >= 500,
                            details={"upstream": scroll_response.text[:4096]})

    try:
        search_data = search_response.json()
        search_results = search_data.get("result", search_data)
        if not isinstance(search_results, list):
            search_results = []
        scroll_data = scroll_response.json()
        scroll_result = scroll_data.get("result", {})
        scroll_points = scroll_result.get("points", []) if isinstance(scroll_result, dict) else []
    except ValueError as exc:
        raise ServiceError(502, "INVALID_QDRANT_RESPONSE", "Qdrant returned invalid JSON") from exc

    merged: dict[str, RetrieveCandidate] = {}
    vector_scores: dict[str, float] = {}
    for point in search_results:
        payload = point.get("payload", {}) if isinstance(point, dict) else {}
        candidate = candidate_from_payload(payload, float(point.get("score", 0.0)))
        if candidate:
            identity = candidate_identity(payload, point.get("id"))
            merged[identity] = candidate
            vector_scores[identity] = float(point.get("score", 0.0))

    keyword_points: list[dict[str, Any]] = []
    for point in scroll_points:
        if isinstance(point, dict):
            payload = point.get("payload", {})
            if payload:
                keyword_points.append(payload)
    normalized_keyword = keyword_scores(request.question, [payload.get("text", "") for payload in keyword_points])
    for index, payload in enumerate(keyword_points):
        candidate = candidate_from_payload(payload)
        if not candidate:
            continue
        identity = candidate_identity(payload)
        existing = merged.get(identity)
        if existing:
            candidate = existing
        merged[identity] = candidate

    for identity, candidate in merged.items():
        vector_score = vector_scores.get(identity)
        if vector_score is not None:
            vector_normalized = max(0.0, min(1.0, (vector_score + 1.0) / 2.0)) if abs(vector_score) > 1.0 or vector_score < 0 else max(0.0, min(1.0, vector_score))
        else:
            vector_normalized = 0.0
        keyword_score = 0.0
        for index, payload in enumerate(keyword_points):
            if candidate_identity(payload) == identity:
                keyword_score = normalized_keyword.get(index, 0.0)
                break
        candidate.vector_score = vector_score
        candidate.keyword_score = keyword_score
        candidate.score = request.hybrid_alpha * vector_normalized + (1.0 - request.hybrid_alpha) * keyword_score

    candidates = sorted(merged.values(), key=lambda item: item.score, reverse=True)[:request.top_k]
    return RetrieveResult(request_id=request.request_id, candidates=candidates)
