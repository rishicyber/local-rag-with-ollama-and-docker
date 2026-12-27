import os
from typing import Any, Literal
from uuid import UUID, uuid4

import httpx
from fastapi import FastAPI, File, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from prometheus_fastapi_instrumentator import Instrumentator

app = FastAPI(title="RAG API Gateway", version="0.1.0")
Instrumentator().instrument(app).expose(app)

INGESTION_URL = os.getenv("INGESTION_SERVICE_URL", "http://ingestion-service:8000").rstrip("/")
RETRIEVAL_URL = os.getenv("RETRIEVAL_SERVICE_URL", "http://retrieval-service:8000").rstrip("/")
RERANKING_URL = os.getenv("RERANKING_SERVICE_URL", "http://reranking-service:8000").rstrip("/")
LLM_URL = os.getenv("LLM_SERVICE_URL", "http://llm-service:8000").rstrip("/")
INTERNAL_TIMEOUT_SECONDS = float(os.getenv("INTERNAL_HTTP_TIMEOUT_SECONDS", "60"))
INGESTION_TIMEOUT_SECONDS = float(os.getenv("INGESTION_HTTP_TIMEOUT_SECONDS", "30"))


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc):
    return error_response(
        400,
        "INVALID_REQUEST",
        "The request body or parameters are invalid.",
        details={"errors": exc.errors(include_url=False)},
    )


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)


class ErrorResponse(ContractModel):
    schema_version: Literal["1.0"] = "1.0"
    code: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=4096)
    retryable: bool = False
    details: dict[str, Any] = Field(default_factory=dict)


class QuestionRequest(ContractModel):
    schema_version: Literal["1.0"] = "1.0"
    question: str = Field(min_length=1, max_length=10000)
    filters: dict[str, Any] = Field(default_factory=dict)
    top_k: int = Field(default=20, ge=1, le=200)


class RetrieveCandidate(ContractModel):
    chunk: dict[str, Any]
    score: float
    vector_score: float | None = None
    keyword_score: float | None = None


class RetrieveResult(ContractModel):
    schema_version: Literal["1.0"] = "1.0"
    request_id: UUID
    candidates: list[RetrieveCandidate] = Field(default_factory=list)


class RerankResult(ContractModel):
    schema_version: Literal["1.0"] = "1.0"
    request_id: UUID
    candidates: list[RetrieveCandidate] = Field(default_factory=list)
    model: str = Field(min_length=1, max_length=255)


class GenerateResult(ContractModel):
    schema_version: Literal["1.0"] = "1.0"
    request_id: UUID
    answer: str
    sources: list[dict[str, Any]] = Field(default_factory=list)
    model: str = Field(min_length=1, max_length=255)


def error_response(status_code: int, code: str, message: str,
                   *, retryable: bool = False, details: dict[str, Any] | None = None) -> JSONResponse:
    error = ErrorResponse(
        code=code,
        message=message,
        retryable=retryable,
        details=details or {},
    )
    return JSONResponse(status_code=status_code, content=error.model_dump(mode="json"))


def upstream_error(service: str, exc: httpx.TimeoutException) -> JSONResponse:
    return error_response(
        504,
        f"{service.upper()}_TIMEOUT",
        f"{service} request timed out.",
        retryable=True,
        details={"service": service},
    )


def unavailable_error(service: str, exc: Exception) -> JSONResponse:
    return error_response(
        502,
        f"{service.upper()}_UNAVAILABLE",
        f"Could not communicate with {service}.",
        retryable=True,
        details={"service": service, "error": type(exc).__name__},
    )


def upstream_http_error(service: str, response: httpx.Response) -> JSONResponse:
    try:
        payload = response.json()
        error = ErrorResponse.model_validate(payload)
        return JSONResponse(
            status_code=504 if response.status_code == 504 else 502,
            content=error.model_dump(mode="json"),
        )
    except (ValueError, ValidationError):
        return error_response(
            504 if response.status_code == 504 else 502,
            f"{service.upper()}_ERROR",
            f"{service} returned HTTP {response.status_code}.",
            retryable=response.status_code >= 500,
            details={"upstream_status": response.status_code},
        )


@app.get("/health")
def health():
    return {"status": "ok", "service": "api-gateway"}


@app.post("/api/v1/documents", status_code=202)
async def upload_document(file: UploadFile = File(...)):
    try:
        async with httpx.AsyncClient(timeout=INGESTION_TIMEOUT_SECONDS) as client:
            response = await client.post(
                f"{INGESTION_URL}/v1/documents",
                files={"file": (file.filename, await file.read(), file.content_type)},
            )
    except httpx.TimeoutException:
        return upstream_error("ingestion", httpx.TimeoutException("timeout"))
    except httpx.RequestError as exc:
        return unavailable_error("ingestion", exc)

    if response.status_code >= 400:
        if response.status_code in (400, 413):
            try:
                payload = response.json()
                error = ErrorResponse.model_validate(payload)
                return JSONResponse(
                    status_code=response.status_code,
                    content=error.model_dump(mode="json"),
                )
            except (ValueError, ValidationError):
                pass
        return upstream_http_error("ingestion", response)
    try:
        return response.json()
    except ValueError:
        return error_response(502, "INGESTION_INVALID_RESPONSE", "Ingestion returned invalid JSON.")


@app.get("/api/v1/documents/{document_id}")
async def get_document(document_id: UUID):
    try:
        async with httpx.AsyncClient(timeout=INGESTION_TIMEOUT_SECONDS) as client:
            response = await client.get(f"{INGESTION_URL}/v1/documents/{document_id}")
    except httpx.TimeoutException:
        return upstream_error("ingestion", httpx.TimeoutException("timeout"))
    except httpx.RequestError as exc:
        return unavailable_error("ingestion", exc)

    if response.status_code >= 400:
        if response.status_code == 404:
            try:
                payload = response.json()
                error = ErrorResponse.model_validate(payload)
                return JSONResponse(status_code=404, content=error.model_dump(mode="json"))
            except (ValueError, ValidationError):
                pass
        return upstream_http_error("ingestion", response)
    try:
        return response.json()
    except ValueError:
        return error_response(502, "INGESTION_INVALID_RESPONSE", "Ingestion returned invalid JSON.")


@app.post("/api/v1/questions")
async def answer_question(request: QuestionRequest):
    request_id = uuid4()
    retrieve_payload = {
        "schema_version": "1.0",
        "request_id": str(request_id),
        "question": request.question,
        "filters": request.filters,
        "top_k": request.top_k,
        "hybrid_alpha": 0.5,
    }

    async with httpx.AsyncClient(timeout=INTERNAL_TIMEOUT_SECONDS) as client:
        try:
            response = await client.post(f"{RETRIEVAL_URL}/v1/retrieve", json=retrieve_payload)
        except httpx.TimeoutException as exc:
            return upstream_error("retrieval", exc)
        except httpx.RequestError as exc:
            return unavailable_error("retrieval", exc)
        if response.status_code >= 400:
            return upstream_http_error("retrieval", response)
        try:
            retrieve_result = RetrieveResult.model_validate(response.json())
        except (ValueError, ValidationError):
            return error_response(502, "RETRIEVAL_INVALID_RESPONSE", "Retrieval returned invalid contract data.")
        if retrieve_result.request_id != request_id:
            return error_response(502, "RETRIEVAL_REQUEST_ID_MISMATCH", "Retrieval returned a different request_id.")

        candidates = retrieve_result.candidates
        if candidates:
            rerank_payload = {
                "schema_version": "1.0",
                "request_id": str(request_id),
                "question": request.question,
                "candidates": [candidate.model_dump(mode="json") for candidate in candidates],
                "top_k": min(5, len(candidates)),
            }
            try:
                response = await client.post(f"{RERANKING_URL}/v1/rerank", json=rerank_payload)
            except httpx.TimeoutException as exc:
                return upstream_error("reranking", exc)
            except httpx.RequestError as exc:
                return unavailable_error("reranking", exc)
            if response.status_code >= 400:
                return upstream_http_error("reranking", response)
            try:
                rerank_result = RerankResult.model_validate(response.json())
            except (ValueError, ValidationError):
                return error_response(502, "RERANKING_INVALID_RESPONSE", "Reranking returned invalid contract data.")
            if rerank_result.request_id != request_id:
                return error_response(502, "RERANKING_REQUEST_ID_MISMATCH", "Reranking returned a different request_id.")
            context = rerank_result.candidates
        else:
            context = []

        generate_payload = {
            "schema_version": "1.0",
            "request_id": str(request_id),
            "question": request.question,
            "context": [candidate.model_dump(mode="json") for candidate in context],
        }
        try:
            response = await client.post(f"{LLM_URL}/v1/generate", json=generate_payload)
        except httpx.TimeoutException as exc:
            return upstream_error("llm", exc)
        except httpx.RequestError as exc:
            return unavailable_error("llm", exc)
        if response.status_code >= 400:
            return upstream_http_error("llm", response)
        try:
            generate_result = GenerateResult.model_validate(response.json())
        except (ValueError, ValidationError):
            return error_response(502, "LLM_INVALID_RESPONSE", "LLM returned invalid contract data.")
        if generate_result.request_id != request_id:
            return error_response(502, "LLM_REQUEST_ID_MISMATCH", "LLM returned a different request_id.")
        return generate_result
