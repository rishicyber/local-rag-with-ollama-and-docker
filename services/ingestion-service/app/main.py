import hashlib
import json
import aio_pika
import httpx
import asyncpg
from datetime import datetime
from contextlib import asynccontextmanager
from pathlib import PurePosixPath
from uuid import UUID, uuid4, uuid5, NAMESPACE_URL

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
from prometheus_fastapi_instrumentator import Instrumentator

from .config import Settings
from .database import connect
from .messaging import RabbitMessenger, event
from .parsing import ALLOWED_SUFFIXES, chunk_text, extension_for, parse_document
from .storage import ObjectStorage
from .vector import QdrantClient
from .processing import duplicate_job_action, retry_action, validate_embed_result


settings = Settings()


class DocumentStatus(BaseModel):
    document_id: UUID
    filename: str
    content_type: str
    byte_size: int
    sha256: str | None = None
    object_key: str | None = None
    status: str
    job_id: UUID
    chunk_count: int
    created_at: datetime
    updated_at: datetime
    error: dict | None = None


async def set_status(pool, document_id: str, job_id: str, status: str, error: str | None = None):
    error_value = None
    if error:
        error_value = json.dumps(error) if isinstance(error, dict) else error
    async with pool.acquire() as connection:
        async with connection.transaction():
            await connection.execute(
                "UPDATE documents SET status=$1, error=$2, updated_at=NOW() WHERE document_id=$3",
                status,
                error_value,
                UUID(document_id),
            )
            await connection.execute(
                "UPDATE ingestion_jobs SET status=$1, error=$2, updated_at=NOW() WHERE job_id=$3",
                status,
                error_value,
                UUID(job_id),
            )


async def process_document(app: FastAPI, message: dict):
    document_id = message["document_id"]
    job_id = message["job_id"]
    payload = message["payload"]
    trace_id = message.get("trace_id")
    attempt = message.get("_attempt", 1)
    stages = (
        ("parsing", 10),
        ("cleaning", 30),
        ("chunking", 50),
        ("embedding", 70),
        ("indexing", 90),
    )
    stage_errors = {
        "parsing": "PARSE_FAILED",
        "cleaning": "CLEAN_FAILED",
        "chunking": "CHUNK_FAILED",
        "embedding": "EMBED_FAILED",
        "indexing": "INDEX_FAILED",
    }
    current_stage = "parsing"

    try:
        await set_status(app.state.db, document_id, job_id, "parsing")
        await app.state.rabbit.publish(
            "document.ingest.processing",
            event(document_id, job_id, "document.ingest.processing",
                 {"stage": "parsing", "progress": 10, "attempt": attempt}, trace_id),
        )
        content = await run_in_threadpool(
            app.state.storage.get,
            payload["original_object_key"],
        )
        text = await run_in_threadpool(parse_document, payload["filename"], content)
        await set_status(app.state.db, document_id, job_id, "cleaning")
        await app.state.rabbit.publish(
            "document.ingest.processing",
            event(document_id, job_id, "document.ingest.processing",
                 {"stage": "cleaning", "progress": 30, "attempt": attempt}, trace_id),
        )
        current_stage = "cleaning"
        chunks = await run_in_threadpool(
            chunk_text, text, settings.chunk_size, settings.chunk_overlap
        )
        if not chunks:
            raise ValueError("Document contains no extractable text")
        await set_status(app.state.db, document_id, job_id, "chunking")
        await app.state.rabbit.publish(
            "document.ingest.processing",
            event(document_id, job_id, "document.ingest.processing",
                 {"stage": "chunking", "progress": 50, "message": f"{len(chunks)} chunks", "attempt": attempt}, trace_id),
        )
        current_stage = "chunking"

        await set_status(app.state.db, document_id, job_id, "embedding")
        await app.state.rabbit.publish(
            "document.ingest.processing",
            event(document_id, job_id, "document.ingest.processing",
                 {"stage": "embedding", "progress": 70, "attempt": attempt}, trace_id),
        )
        request_id = uuid4()
        embeddings = []
        dimensions = None
        for batch_start in range(0, len(chunks), 256):
            batch = chunks[batch_start:batch_start + 256]
            batch_request_id = uuid4()
            async with httpx.AsyncClient(timeout=settings.embedding_timeout) as client:
                response = await client.post(
                    f"{settings.embedding_service_url}/v1/embed",
                    json={
                        "schema_version": "1.0",
                        "request_id": str(batch_request_id),
                        "input_type": "document",
                        "inputs": batch,
                        "model": None,
                    },
                )
                response.raise_for_status()
                embed_result = response.json()
            batch_embeddings, batch_dimensions = validate_embed_result(embed_result, batch_request_id, len(batch))
            if dimensions is not None and dimensions != batch_dimensions:
                raise ValueError("Embedding dimensions changed between batches")
            dimensions = batch_dimensions
            embeddings.extend(batch_embeddings)
        current_stage = "embedding"

        await set_status(app.state.db, document_id, job_id, "indexing")
        await app.state.rabbit.publish(
            "document.ingest.processing",
            event(document_id, job_id, "document.ingest.processing",
                 {"stage": "indexing", "progress": 90, "attempt": attempt}, trace_id),
        )
        current_stage = "indexing"
        qdrant = QdrantClient(settings.qdrant_url, settings.qdrant_collection, settings.qdrant_timeout)
        await qdrant.ensure_collection(dimensions)
        await qdrant.delete_document(document_id)
        points = []
        chunk_ids = []

        async with app.state.db.acquire() as connection:
            async with connection.transaction():
                await connection.execute(
                    "DELETE FROM document_chunks WHERE document_id=$1",
                    UUID(document_id),
                )
                for index, chunk in enumerate(chunks):
                    chunk_id = uuid5(NAMESPACE_URL, f"document:{document_id}:chunk:{index}")
                    chunk_ids.append(chunk_id)
                    await connection.execute(
                        """
                        INSERT INTO document_chunks (document_id, job_id, chunk_id, chunk_index, text)
                        VALUES ($1, $2, $3, $4, $5)
                        """,
                        UUID(document_id),
                        UUID(job_id),
                        chunk_id,
                        index,
                        chunk,
                    )
        points = [{
            "id": str(chunk_id),
            "vector": embeddings[index],
            "payload": {
                "document_id": str(document_id),
                "filename": payload["filename"],
                "chunk_id": str(chunk_id),
                "chunk_index": index,
                "page_start": None,
                "page_end": None,
                "sha256": payload.get("sha256"),
                "text": chunk,
            },
        } for index, (chunk, chunk_id) in enumerate(zip(chunks, chunk_ids))]
        await qdrant.upsert(points)

        async with app.state.db.acquire() as connection:
            await connection.execute(
                "UPDATE documents SET status='completed', chunk_count=$1, error=NULL, updated_at=NOW() WHERE document_id=$2",
                len(chunks),
                UUID(document_id),
            )
            await connection.execute(
                "UPDATE ingestion_jobs SET status='completed', error=NULL, updated_at=NOW() WHERE job_id=$1",
                UUID(job_id),
            )

        await app.state.rabbit.publish(
            "document.ingest.completed",
            event(
                document_id,
                job_id,
                "document.ingest.completed",
                {"chunk_count": len(chunks), "indexed_count": len(points), "collection": settings.qdrant_collection},
                trace_id,
            ),
        )
        return True, None
    except Exception as exc:
        message_text = f"{type(exc).__name__}: {exc}"
        terminal = attempt >= 3
        error = {
            "schema_version": "1.0",
            "code": stage_errors.get(current_stage, "INGESTION_FAILED"),
            "message": message_text,
            "retryable": not terminal,
            "details": {"stage": current_stage},
        }
        await set_status(
            app.state.db,
            document_id,
            job_id,
            "failed" if terminal else current_stage,
            error if terminal else None,
        )
        await app.state.rabbit.publish(
            "document.ingest.failed",
            event(
                document_id,
                job_id,
                "document.ingest.failed",
                {"stage": current_stage, "code": error["code"], "message": message_text, "retryable": not terminal, "attempt": attempt},
                trace_id,
            ),
        )
        return False, current_stage


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.db = None
    app.state.rabbit = None
    app.state.storage = None
    app.state.ready = False

    try:
        app.state.db = await connect(settings)
        app.state.storage = ObjectStorage(settings)
        await run_in_threadpool(app.state.storage.ensure_bucket)
        app.state.rabbit = RabbitMessenger(settings)
        await app.state.rabbit.connect()

        queue = await app.state.rabbit.channel.declare_queue(
            "ingestion.document.requests",
            durable=True,
            arguments={"x-dead-letter-exchange": "rag.dlx"},
        )
        await queue.bind(app.state.rabbit.exchange, routing_key="document.ingest.requested")

        async def consume(incoming):
            async with incoming.process():
                message = json.loads(incoming.body.decode("utf-8"))
                if message.get("schema_version") != "1.0":
                    await app.state.rabbit.publish_dead_letter(message)
                    return
                if message.get("event_type") != "document.ingest.requested":
                    await app.state.rabbit.publish_dead_letter(message)
                    return
                headers = incoming.headers or {}
                attempt = int(headers.get("attempt", 1))
                message["_attempt"] = attempt
                success, _ = await process_document(app, message)
                if not success:
                    if retry_action(attempt) == "retry":
                        await app.state.rabbit.publish_retry(message, attempt + 1)
                    else:
                        await app.state.rabbit.publish_dead_letter(message)

        await queue.consume(consume)
        app.state.ready = True
    except Exception as exc:
        print(f"Ingestion startup dependencies unavailable: {type(exc).__name__}: {exc}")

    yield

    if app.state.rabbit:
        await app.state.rabbit.close()
    if app.state.db:
        await app.state.db.close()


app = FastAPI(
    title="Ingestion Service",
    version="1.0.0",
    lifespan=lifespan,
)
Instrumentator().instrument(app).expose(app)


@app.get("/health")
async def health():
    if not app.state.ready:
        raise HTTPException(status_code=503, detail="Ingestion dependencies are not ready")
    return {"status": "ok", "service": "ingestion"}


@app.post("/v1/documents", status_code=202)
async def accept_document(file: UploadFile = File(...)):
    if not app.state.ready:
        raise HTTPException(status_code=503, detail="Ingestion dependencies are not ready")

    suffix = extension_for(file.filename)
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(status_code=415, detail="Only PDF, DOCX, and TXT files are supported")

    content = await file.read()
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="Uploaded file exceeds the configured size limit")

    digest = hashlib.sha256(content).hexdigest()
    async with app.state.db.acquire() as connection:
        existing = await connection.fetchrow(
            """
            SELECT document_id, job_id, status, filename, object_key, byte_size, content_type
            FROM documents WHERE sha256=$1
            """,
            digest,
        )
        if existing:
            if duplicate_job_action(existing["status"]) == "reprocess":
                new_job_id = uuid4()
                await connection.execute(
                    "UPDATE documents SET status='accepted', job_id=$1, error=NULL, updated_at=NOW() WHERE document_id=$2",
                    new_job_id,
                    existing["document_id"],
                )
                await connection.execute(
                    "INSERT INTO ingestion_jobs (job_id, document_id, status) VALUES ($1,$2,'accepted')",
                    new_job_id,
                    existing["document_id"],
                )
                await app.state.rabbit.publish(
                    "document.ingest.requested",
                    event(
                        str(existing["document_id"]),
                        str(new_job_id),
                        "document.ingest.requested",
                        {
                            "original_object_key": existing["object_key"],
                            "filename": existing["filename"],
                            "byte_size": existing["byte_size"],
                            "content_type": existing["content_type"],
                            "sha256": digest,
                        },
                    ),
                )
                return {
                    "schema_version": "1.0",
                    "document_id": str(existing["document_id"]),
                    "job_id": str(new_job_id),
                    "status": "accepted",
                    "filename": existing["filename"],
                }
            return {
                "schema_version": "1.0",
                "document_id": str(existing["document_id"]),
                "job_id": str(existing["job_id"]),
                "status": "accepted",
                "filename": existing["filename"],
            }

        document_id = uuid4()
        job_id = uuid4()
        safe_name = PurePosixPath(file.filename or "document").name
        object_key = f"originals/{document_id}/{safe_name}"

        await run_in_threadpool(
            app.state.storage.put,
            object_key,
            content,
            file.content_type or "application/octet-stream",
        )
        try:
            await connection.execute(
                """
                INSERT INTO documents (
                    document_id, job_id, filename, content_type, extension, byte_size,
                    sha256, object_key, status
                ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,'accepted')
                """,
                document_id,
                job_id,
                safe_name,
                file.content_type,
                suffix,
                len(content),
                digest,
                object_key,
            )
            await connection.execute(
                "INSERT INTO ingestion_jobs (job_id, document_id, status) VALUES ($1,$2,'accepted')",
                job_id,
                document_id,
            )
        except asyncpg.UniqueViolationError:
            raced = await connection.fetchrow(
                "SELECT document_id, job_id, status, filename, object_key, byte_size, content_type FROM documents WHERE sha256=$1",
                digest,
            )
            if raced:
                if duplicate_job_action(raced["status"]) == "reprocess":
                    raced_job_id = uuid4()
                    await connection.execute(
                        "UPDATE documents SET status='accepted', job_id=$1, error=NULL, updated_at=NOW() WHERE document_id=$2",
                        raced_job_id,
                        raced["document_id"],
                    )
                    await connection.execute(
                        "INSERT INTO ingestion_jobs (job_id, document_id, status) VALUES ($1,$2,'accepted')",
                        raced_job_id,
                        raced["document_id"],
                    )
                    await app.state.rabbit.publish(
                        "document.ingest.requested",
                        event(
                            str(raced["document_id"]),
                            str(raced_job_id),
                            "document.ingest.requested",
                            {
                                "original_object_key": raced["object_key"],
                                "filename": raced["filename"],
                                "byte_size": raced["byte_size"],
                                "content_type": raced["content_type"],
                                "sha256": digest,
                            },
                        ),
                    )
                    return {
                        "schema_version": "1.0",
                        "document_id": str(raced["document_id"]),
                        "job_id": str(raced_job_id),
                        "status": "accepted",
                        "filename": raced["filename"],
                    }
                return {
                    "schema_version": "1.0",
                    "document_id": str(raced["document_id"]),
                    "job_id": str(raced["job_id"]),
                    "status": "accepted",
                    "filename": raced["filename"],
                }

    await app.state.rabbit.publish(
        "document.ingest.requested",
        event(
            str(document_id),
            str(job_id),
            "document.ingest.requested",
            {
                "original_object_key": object_key,
                "filename": safe_name,
                "byte_size": len(content),
                "content_type": file.content_type,
                "sha256": digest,
            },
        ),
    )
    return {
        "schema_version": "1.0",
        "document_id": str(document_id),
        "job_id": str(job_id),
        "status": "accepted",
        "filename": safe_name,
    }


@app.get("/v1/documents/{document_id}", response_model=DocumentStatus)
async def get_document(document_id: UUID):
    if not app.state.ready:
        raise HTTPException(status_code=503, detail="Ingestion dependencies are not ready")
    async with app.state.db.acquire() as connection:
        row = await connection.fetchrow(
            """
            SELECT document_id, job_id, filename, content_type, byte_size, sha256,
                   object_key, status, chunk_count, created_at, updated_at, error
            FROM documents WHERE document_id=$1
            """,
            document_id,
        )
    if not row:
        raise HTTPException(status_code=404, detail="Document not found")
    data = dict(row)
    data["content_type"] = data["content_type"] or "application/octet-stream"
    if isinstance(data["error"], str):
        try:
            data["error"] = json.loads(data["error"])
        except json.JSONDecodeError:
            data["error"] = {
                "schema_version": "1.0",
                "code": "INGESTION_FAILED",
                "message": data["error"],
                "retryable": False,
                "details": {},
            }
    return DocumentStatus(**data)
