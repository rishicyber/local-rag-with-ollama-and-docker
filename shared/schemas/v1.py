from datetime import datetime
from enum import Enum
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


SCHEMA_VERSION = "1.0"


class ContractModel(BaseModel):
    """Base model for forward-compatible contract validation."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)


class DocumentStatus(str, Enum):
    accepted = "accepted"
    parsing = "parsing"
    cleaning = "cleaning"
    chunking = "chunking"
    embedding = "embedding"
    indexing = "indexing"
    completed = "completed"
    failed = "failed"


class ErrorResponse(ContractModel):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    code: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=4096)
    retryable: bool = False
    details: dict[str, Any] = Field(default_factory=dict)


class DocumentUploadAccepted(ContractModel):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    document_id: UUID
    job_id: UUID
    status: Literal["accepted"] = "accepted"


class DocumentUploadMetadata(ContractModel):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    document_id: UUID
    filename: str = Field(min_length=1, max_length=1024)
    content_type: str = Field(min_length=1, max_length=255)
    byte_size: int = Field(ge=0)
    sha256: str | None = Field(default=None, pattern=r"^[a-fA-F0-9]{64}$")
    object_key: str | None = Field(default=None, max_length=2048)
    status: DocumentStatus
    job_id: UUID
    chunk_count: int | None = Field(default=None, ge=0)
    created_at: datetime
    updated_at: datetime
    error: ErrorResponse | None = None


class ChunkMetadata(ContractModel):
    document_id: UUID
    filename: str
    chunk_id: UUID
    chunk_index: int = Field(ge=0)
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    section: str | None = None
    sha256: str | None = Field(default=None, pattern=r"^[a-fA-F0-9]{64}$")


class Chunk(ContractModel):
    chunk_id: UUID
    document_id: UUID
    text: str = Field(min_length=1)
    metadata: ChunkMetadata


class EmbedRequest(ContractModel):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    request_id: UUID
    input_type: Literal["document", "query"]
    inputs: list[str] = Field(min_length=1, max_length=256)
    model: str | None = Field(default=None, max_length=255)


class EmbedResult(ContractModel):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    request_id: UUID
    embeddings: list[list[float]] = Field(min_length=1)
    model: str = Field(min_length=1, max_length=255)
    dimensions: int = Field(gt=0)


class QuestionRequest(ContractModel):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    question: str = Field(min_length=1, max_length=10000)
    filters: dict[str, Any] = Field(default_factory=dict)
    top_k: int = Field(default=20, ge=1, le=200)


class RetrieveRequest(ContractModel):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    request_id: UUID
    question: str = Field(min_length=1, max_length=10000)
    filters: dict[str, Any] = Field(default_factory=dict)
    top_k: int = Field(default=20, ge=1, le=200)
    hybrid_alpha: float = Field(default=0.5, ge=0.0, le=1.0)


class RetrieveCandidate(ContractModel):
    chunk: Chunk
    score: float
    vector_score: float | None = None
    keyword_score: float | None = None


class RetrieveResult(ContractModel):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    request_id: UUID
    candidates: list[RetrieveCandidate] = Field(default_factory=list)


class RerankRequest(ContractModel):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    request_id: UUID
    question: str = Field(min_length=1, max_length=10000)
    candidates: list[RetrieveCandidate] = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=100)
    model: str | None = Field(default=None, max_length=255)


class RerankResult(ContractModel):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    request_id: UUID
    candidates: list[RetrieveCandidate] = Field(default_factory=list)
    model: str = Field(min_length=1, max_length=255)


class GenerateRequest(ContractModel):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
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
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    request_id: UUID
    answer: str
    sources: list[SourceReference] = Field(default_factory=list)
    model: str = Field(min_length=1, max_length=255)


class DocumentIngestRequestedPayload(ContractModel):
    original_object_key: str = Field(min_length=1, max_length=2048)
    filename: str = Field(min_length=1, max_length=1024)
    content_type: str = Field(min_length=1, max_length=255)
    byte_size: int = Field(ge=0)
    sha256: str | None = Field(default=None, pattern=r"^[a-fA-F0-9]{64}$")


class DocumentIngestProcessingPayload(ContractModel):
    stage: Literal["parsing", "cleaning", "chunking", "embedding", "indexing"]
    progress: int = Field(ge=0, le=100)
    message: str | None = Field(default=None, max_length=4096)
    attempt: int = Field(default=1, ge=1)


class DocumentIngestCompletedPayload(ContractModel):
    chunk_count: int = Field(ge=0)
    indexed_count: int = Field(ge=0)
    collection: str = Field(min_length=1, max_length=255)


class DocumentIngestFailedPayload(ContractModel):
    stage: Literal["accepted", "parsing", "cleaning", "chunking", "embedding", "indexing"]
    code: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=4096)
    retryable: bool
    attempt: int = Field(ge=1)


class RabbitMQEvent(ContractModel):
    event_id: UUID
    document_id: UUID
    job_id: UUID
    event_type: Literal[
        "document.ingest.requested",
        "document.ingest.processing",
        "document.ingest.completed",
        "document.ingest.failed",
    ]
    occurred_at: datetime
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    trace_id: UUID | None = None
    payload: (
        DocumentIngestRequestedPayload
        | DocumentIngestProcessingPayload
        | DocumentIngestCompletedPayload
        | DocumentIngestFailedPayload
    )
