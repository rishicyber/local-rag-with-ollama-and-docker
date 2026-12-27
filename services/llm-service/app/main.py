import os
import httpx
from typing import Any, Literal
from uuid import UUID

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from prometheus_fastapi_instrumentator import Instrumentator

app = FastAPI(title="LLM Service", version="0.1.0")
Instrumentator().instrument(app).expose(app)

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://host.docker.internal:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5-coder:3b")
OLLAMA_TIMEOUT_SECONDS = float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "120"))


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)


class ErrorResponse(ContractModel):
    schema_version: Literal["1.0"] = "1.0"
    code: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=4096)
    retryable: bool = False
    details: dict[str, Any] = Field(default_factory=dict)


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


class GenerateRequest(ContractModel):
    schema_version: Literal["1.0"] = "1.0"
    request_id: UUID
    question: str = Field(min_length=1, max_length=10000)
    context: list[RetrieveCandidate] = Field(default_factory=list)
    model: str | None = Field(default=None, max_length=255)


class SourceReference(ContractModel):
    document_id: UUID
    filename: str
    chunk_id: UUID
    chunk_index: int = Field(ge=0)
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    text_excerpt: str = Field(min_length=1, max_length=2000)


class GenerateResult(ContractModel):
    schema_version: Literal["1.0"] = "1.0"
    request_id: UUID
    answer: str
    sources: list[SourceReference] = Field(default_factory=list)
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


def source_references(context: list[RetrieveCandidate]) -> list[SourceReference]:
    sources = []
    for candidate in context:
        chunk = candidate.chunk
        metadata = chunk.metadata
        sources.append(SourceReference(
            document_id=metadata.document_id,
            filename=metadata.filename,
            chunk_id=metadata.chunk_id,
            chunk_index=metadata.chunk_index,
            page_start=metadata.page_start,
            page_end=metadata.page_end,
            text_excerpt=chunk.text[:2000],
        ))
    return sources


def build_prompt(question: str, context: list[RetrieveCandidate]) -> str:
    evidence = []
    for index, candidate in enumerate(context, start=1):
        metadata = candidate.chunk.metadata
        location = f"chunk {metadata.chunk_index}"
        if metadata.page_start is not None:
            location += f", pages {metadata.page_start}"
            if metadata.page_end is not None:
                location += f"-{metadata.page_end}"
        evidence.append(
            f"[{index}] {metadata.filename} ({location})\n{candidate.chunk.text}"
        )
    return (
        "Answer the question using only the evidence below. "
        "Ground every factual claim in the evidence and cite sources using [n]. "
        "If the evidence does not contain enough information, say that explicitly.\n\n"
        "Evidence:\n" + "\n\n".join(evidence) +
        f"\n\nQuestion: {question}\nAnswer:"
    )


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "llm",
        "ollama_base_url": OLLAMA_BASE_URL,
        "ollama_model": OLLAMA_MODEL,
    }


@app.post("/v1/generate")
async def generate(request: GenerateRequest):
    sources = source_references(request.context)
    model = request.model or OLLAMA_MODEL

    if not request.context:
        result = GenerateResult(
            request_id=request.request_id,
            answer="I don't have enough retrieved context to answer this question.",
            sources=[],
            model=model,
        )
        return result

    prompt = build_prompt(request.question, request.context)
    try:
        async with httpx.AsyncClient(timeout=OLLAMA_TIMEOUT_SECONDS) as client:
            response = await client.post(
                f"{OLLAMA_BASE_URL}/api/generate",
                json={"model": model, "prompt": prompt, "stream": False},
            )
    except httpx.TimeoutException:
        return error_response(
            504,
            "OLLAMA_TIMEOUT",
            "Ollama generation timed out.",
            retryable=True,
            details={"base_url": OLLAMA_BASE_URL, "model": model},
        )
    except httpx.RequestError as exc:
        return error_response(
            502,
            "OLLAMA_UNAVAILABLE",
            "Could not connect to Ollama.",
            retryable=True,
            details={"base_url": OLLAMA_BASE_URL, "error": type(exc).__name__},
        )

    if response.status_code >= 400:
        detail = ""
        try:
            detail = str(response.json())
        except Exception:
            detail = response.text
        return error_response(
            502,
            "OLLAMA_ERROR",
            f"Ollama generation failed with HTTP {response.status_code}.",
            retryable=response.status_code >= 500,
            details={"ollama_status": response.status_code, "ollama_response": detail},
        )

    try:
        payload = response.json()
    except ValueError:
        return error_response(502, "OLLAMA_INVALID_RESPONSE", "Ollama returned invalid JSON.")

    answer = payload.get("response")
    if answer is None:
        message = payload.get("message")
        if isinstance(message, dict):
            answer = message.get("content")
    if not isinstance(answer, str) or not answer.strip():
        return error_response(
            502,
            "OLLAMA_INVALID_RESPONSE",
            "Ollama returned no generated text.",
            details={"ollama_response_keys": sorted(payload.keys())},
        )

    return GenerateResult(
        request_id=request.request_id,
        answer=answer.strip(),
        sources=sources,
        model=model,
    )
