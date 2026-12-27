import asyncio
import importlib
import logging
import math
import os
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated, Any, Literal
from uuid import UUID

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator
from prometheus_fastapi_instrumentator import Instrumentator

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MAX_SCHEMA_INPUTS = 256
MAX_SCHEMA_INPUT_LENGTH = 100_000


@dataclass(frozen=True)
class Settings:
    model: str
    device: str
    batch_size: int
    max_inputs: int
    max_input_characters: int
    max_total_input_characters: int
    inference_timeout_seconds: float
    startup_timeout_seconds: float

    @classmethod
    def from_env(cls) -> "Settings":
        settings = cls(
            model=os.getenv("EMBEDDING_MODEL", DEFAULT_MODEL).strip(),
            device=os.getenv("EMBEDDING_DEVICE", "cpu").strip(),
            batch_size=int(os.getenv("EMBEDDING_BATCH_SIZE", "32")),
            max_inputs=int(os.getenv("EMBEDDING_MAX_INPUTS", str(MAX_SCHEMA_INPUTS))),
            max_input_characters=int(
                os.getenv("EMBEDDING_MAX_INPUT_CHARACTERS", str(MAX_SCHEMA_INPUT_LENGTH))
            ),
            max_total_input_characters=int(
                os.getenv("EMBEDDING_MAX_TOTAL_INPUT_CHARACTERS", "1000000")
            ),
            inference_timeout_seconds=float(
                os.getenv("EMBEDDING_TIMEOUT_SECONDS", "60")
            ),
            startup_timeout_seconds=float(
                os.getenv("EMBEDDING_STARTUP_TIMEOUT_SECONDS", "600")
            ),
        )
        if not settings.model:
            raise ValueError("EMBEDDING_MODEL must not be empty")
        if len(settings.model) > 255:
            raise ValueError("EMBEDDING_MODEL cannot exceed 255 characters")
        if settings.device not in {"cpu", "cuda", "mps"}:
            raise ValueError("EMBEDDING_DEVICE must be cpu, cuda, or mps")
        if min(
            settings.batch_size,
            settings.max_inputs,
            settings.max_input_characters,
            settings.max_total_input_characters,
        ) < 1:
            raise ValueError("Embedding batch and input limits must be positive")
        if settings.max_inputs > MAX_SCHEMA_INPUTS:
            raise ValueError(f"EMBEDDING_MAX_INPUTS cannot exceed {MAX_SCHEMA_INPUTS}")
        if settings.max_input_characters > MAX_SCHEMA_INPUT_LENGTH:
            raise ValueError(
                "EMBEDDING_MAX_INPUT_CHARACTERS cannot exceed "
                f"{MAX_SCHEMA_INPUT_LENGTH}"
            )
        if settings.inference_timeout_seconds <= 0:
            raise ValueError("EMBEDDING_TIMEOUT_SECONDS must be positive")
        if settings.startup_timeout_seconds <= 0:
            raise ValueError("EMBEDDING_STARTUP_TIMEOUT_SECONDS must be positive")
        return settings


class EmbedRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    schema_version: Literal["1.0"] = "1.0"
    request_id: UUID
    input_type: Literal["document", "query"]
    inputs: Annotated[
        list[Annotated[str, Field(min_length=1, max_length=MAX_SCHEMA_INPUT_LENGTH)]],
        Field(min_length=1, max_length=MAX_SCHEMA_INPUTS),
    ]
    model: str | None = Field(default=None, max_length=255)

    @field_validator("inputs")
    @classmethod
    def reject_blank_inputs(cls, inputs: list[str]) -> list[str]:
        if any(not text.strip() for text in inputs):
            raise ValueError("inputs must not contain blank strings")
        return inputs


class EmbedResult(BaseModel):
    model_config = ConfigDict(extra="allow")

    schema_version: Literal["1.0"] = "1.0"
    request_id: UUID
    embeddings: list[list[float]] = Field(min_length=1)
    model: str = Field(min_length=1, max_length=255)
    dimensions: int = Field(gt=0)


def load_model(settings: Settings) -> tuple[Any, int]:
    sentence_transformers = importlib.import_module("sentence_transformers")
    model = sentence_transformers.SentenceTransformer(
        settings.model,
        device=settings.device,
    )
    dimensions = model.get_sentence_embedding_dimension()
    if not isinstance(dimensions, int) or dimensions <= 0:
        raise ValueError(
            f"Model {settings.model!r} did not report a valid embedding dimension"
        )
    return model, dimensions


def encode_inputs(
    model: Any,
    texts: list[str],
    batch_size: int,
    inference_lock: threading.Lock,
) -> list[list[float]]:
    with inference_lock:
        encoded = model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
    rows = encoded.tolist()
    vectors: list[list[float]] = []
    for row in rows:
        vector = [float(value) for value in row]
        if not vector or not all(math.isfinite(value) for value in vector):
            raise ValueError("The embedding model returned an invalid dense vector")
        vectors.append(vector)
    return vectors


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.embedding_model = None
    app.state.embedding_dimensions = None
    app.state.model_error = None
    app.state.inference_lock = threading.Lock()
    try:
        settings = Settings.from_env()
        app.state.settings = settings
        app.state.embedding_model, app.state.embedding_dimensions = await asyncio.wait_for(
            asyncio.to_thread(load_model, settings),
            timeout=settings.startup_timeout_seconds,
        )
    except asyncio.TimeoutError:
        app.state.model_error = (
            "model initialization timed out after "
            f"{os.getenv('EMBEDDING_STARTUP_TIMEOUT_SECONDS', '600')} seconds"
        )
        logger.error("Embedding service startup failed: %s", app.state.model_error)
    except Exception as exc:
        app.state.model_error = f"model initialization failed: {exc}"
        logger.exception("Embedding service startup failed")
    yield


app = FastAPI(
    title="Embedding Service",
    version="1.0.0",
    lifespan=lifespan,
)
Instrumentator().instrument(app).expose(app)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "embedding"}


@app.get("/ready")
@app.get("/readiness", include_in_schema=False)
def readiness(request: Request) -> dict[str, Any]:
    if request.app.state.embedding_model is None:
        raise HTTPException(
            status_code=503,
            detail=request.app.state.model_error or "embedding model is not ready",
        )
    return {
        "status": "ready",
        "service": "embedding",
        "model": request.app.state.settings.model,
        "dimensions": request.app.state.embedding_dimensions,
    }


@app.post("/v1/embed", response_model=EmbedResult)
async def embed(request: EmbedRequest, http_request: Request) -> EmbedResult:
    model: Any = http_request.app.state.embedding_model
    if model is None:
        raise HTTPException(
            status_code=503,
            detail=http_request.app.state.model_error or "embedding model is not ready",
        )

    settings: Settings = http_request.app.state.settings
    if request.model is not None and request.model != settings.model:
        raise HTTPException(
            status_code=422,
            detail=f"requested model {request.model!r} does not match configured model",
        )
    if len(request.inputs) > settings.max_inputs:
        raise HTTPException(
            status_code=413,
            detail=f"inputs exceeds the configured limit of {settings.max_inputs}",
        )
    if any(len(text) > settings.max_input_characters for text in request.inputs):
        raise HTTPException(
            status_code=413,
            detail=(
                "an input exceeds the configured limit of "
                f"{settings.max_input_characters} characters"
            ),
        )
    total_characters = sum(map(len, request.inputs))
    if total_characters > settings.max_total_input_characters:
        raise HTTPException(
            status_code=413,
            detail=(
                "inputs exceed the configured total limit of "
                f"{settings.max_total_input_characters} characters"
            ),
        )

    try:
        vectors = await asyncio.wait_for(
            asyncio.to_thread(
                encode_inputs,
                model,
                request.inputs,
                settings.batch_size,
                http_request.app.state.inference_lock,
            ),
            timeout=settings.inference_timeout_seconds,
        )
    except asyncio.TimeoutError as exc:
        raise HTTPException(
            status_code=504,
            detail=(
                "embedding inference timed out after "
                f"{settings.inference_timeout_seconds:g} seconds"
            ),
        ) from exc
    except Exception as exc:
        logger.exception("Embedding inference failed")
        raise HTTPException(status_code=500, detail="embedding inference failed") from exc

    dimensions = http_request.app.state.embedding_dimensions
    if len(vectors) != len(request.inputs) or any(
        len(vector) != dimensions for vector in vectors
    ):
        logger.error("Embedding model returned vectors with unexpected dimensions")
        raise HTTPException(
            status_code=500,
            detail="embedding model returned an unexpected vector shape",
        )
    return EmbedResult(
        request_id=request.request_id,
        embeddings=vectors,
        model=settings.model,
        dimensions=dimensions,
    )
