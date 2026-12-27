# RAG Platform Design

## Purpose

This repository is a modular, containerized RAG learning platform. Documents are uploaded, parsed asynchronously, split into chunks, embedded, indexed for hybrid retrieval, reranked, and used to generate grounded answers with source references.

## Architectural Rules

- Each application service is an independently buildable Docker image.
- REST/HTTP is used for synchronous request/response calls.
- RabbitMQ is used for document-processing work and processing events.
- Services communicate only through documented endpoints or message schemas.
- Replacing a service implementation must not require changes to unrelated services when API and message contracts remain compatible.
- Ollama is the only application dependency that is not containerized; it runs natively on Windows.
- Containers reach Ollama at `http://host.docker.internal:11434`.
- Application configuration is supplied through service-specific environment
  variables; services do not receive the whole `.env` file.
- Local secrets belong in the ignored `.env` file, not source control. Compose
  passes database credentials only to PostgreSQL and ingestion, broker
  credentials only to RabbitMQ and ingestion, and S3 credentials only to the
  object store and ingestion.
- Stateful infrastructure uses named Docker volumes.
- Published development ports bind to host loopback (`127.0.0.1`); containers
  use service-name DNS on Compose's default network.

## Repository Map

- `services/api-gateway/`: External HTTP API and routing.
- `services/ingestion-service/`: Upload acceptance, parsing, chunking, storage, and ingestion jobs.
- `services/embedding-service/`: Document and query embeddings.
- `services/retrieval-service/`: Hybrid retrieval and metadata filtering.
- `services/reranking-service/`: Candidate relevance scoring.
- `services/llm-service/`: Prompt construction and Ollama generation.
- `shared/schemas/`: Versioned API and RabbitMQ contracts.
- `shared/clients/`: Optional small HTTP/client helpers.
- `infrastructure/`: Infrastructure-specific configuration.
- `docker-compose.yml`: Local container topology.
- `.env.example`: Configuration template.

## Service Ownership

| Service | Owns | Stores or accesses |
|---|---|---|
| API Gateway | External API validation and routing | No domain persistence |
| Ingestion | Upload lifecycle, parsing, chunking | S3-compatible object storage, PostgreSQL, RabbitMQ |
| Embedding | Embedding model and vector dimensions | Embedding model runtime |
| Retrieval | Query embedding orchestration and hybrid search | Qdrant, Embedding API |
| Reranking | Relevance scoring | Reranking model/runtime |
| LLM | Prompting, citations, generation | Ollama, retrieved context |

## Compose Startup and Health

Compose gates startup on infrastructure health rather than container creation:

- Ingestion waits for healthy PostgreSQL, RabbitMQ, and S3-compatible storage.
- Retrieval waits for healthy Qdrant and the embedding service.
- The gateway waits for healthy ingestion and retrieval services.
- Application health checks call each service's `/health` endpoint. Ingestion
  reports ready only after its configured PostgreSQL, RabbitMQ, and S3 startup
  dependencies connect; the other checks do not assert that workflows or
  external Ollama inference work.
- PostgreSQL uses `pg_isready`, RabbitMQ uses `rabbitmq-diagnostics`, Qdrant
  checks its REST listener, Redis uses `PING`, SeaweedFS checks its master
  status, and Prometheus/Grafana use their HTTP health endpoints.

The default Compose network resolves `postgres`, `rabbitmq`, `qdrant`, `minio`,
and other services by name. Application containers must use those names and
container ports; host-published ports are for local development only.

Ollama remains outside Compose on Windows. The LLM container uses
`http://host.docker.internal:11434` (with a `host-gateway` mapping) and its
`/health` endpoint is intentionally not an Ollama connectivity probe. Verify
the host API from inside the container using the command in `README.md`.

## External API Contracts

All request and response bodies use JSON unless noted. Contract models are in
`shared/schemas/v1.py`; `schema_version` is always `"1.0"` for this contract version.
Unknown fields are accepted by shared models so producers and consumers can evolve safely.

### `POST /api/v1/documents`

- External gateway endpoint.
- Input: `multipart/form-data` with required binary field `file`.
- Supported media types: `application/pdf`, `application/vnd.openxmlformats-officedocument.wordprocessingml.document`, and `text/plain`.
- Success: `202 Accepted`, body `DocumentUploadAccepted`.
- Forwards the original multipart request to `POST http://ingestion-service:8000/v1/documents`.
- Validation and storage failures: `400`, `413`, or `502` with `ErrorResponse`.

### `GET /api/v1/documents/{document_id}`

- External gateway endpoint.
- Path parameter: UUID `document_id`.
- Success: `200 OK`, body `DocumentUploadMetadata`.
- Forwards to `GET http://ingestion-service:8000/v1/documents/{document_id}`.
- Unknown document: `404`; infrastructure failure: `502`, both with `ErrorResponse`.

### `POST /api/v1/questions`

- External gateway endpoint.
- Input: `{"question": "string", "filters": {}, "top_k": 20}`. An omitted `top_k` means `20`.
- Success: `200 OK`, body `GenerateResult`.
- Orchestration is: `POST retrieval /v1/retrieve`, then `POST reranking /v1/rerank`, then `POST llm /v1/generate`.
- Every call carries the gateway-generated UUID `request_id`; downstream services return the same value.
- Invalid question or filters: `400`; retrieval/rerank/generation failure: `502` or `504`, with `ErrorResponse`.

## Internal HTTP Contracts

### Ingestion

- `POST /v1/documents`
  - Input: `multipart/form-data`, required field `file`.
  - Success: `202`, body `DocumentUploadAccepted`.
- `GET /v1/documents/{document_id}`
  - Success: `200`, body `DocumentUploadMetadata`.

### Embedding

- `POST /v1/embed`
  - Input: `EmbedRequest`.
  - Success: `200`, body `EmbedResult`.
  - `input_type` is `document` or `query`; document and query inputs must use the same configured collection model and dimensions.

### Retrieval

- `POST /v1/retrieve`
  - Input: `RetrieveRequest`.
  - Success: `200`, body `RetrieveResult`.
  - Retrieval calls `POST http://embedding-service:8000/v1/embed` with `input_type: "query"` and then performs hybrid vector/keyword search.

### Reranking

- `POST /v1/rerank`
  - Input: `RerankRequest`.
  - Success: `200`, body `RerankResult`.
  - Returned candidates are ordered from highest to lowest rerank score.

### LLM

- `POST /v1/generate`
  - Input: `GenerateRequest`.
  - Success: `200`, body `GenerateResult`.
  - Context is supplied only as reranked `RetrieveCandidate` values; no service may perform database or object-storage lookups directly.

All application services expose `GET /health` on port `8000`. Health responses report service status and may include dependency readiness fields.

## Metrics and Grafana

All six FastAPI services expose `GET /metrics` using
`prometheus-fastapi-instrumentator`; instrumentation adds request counters,
duration histograms, and related HTTP metrics without changing application
contracts. Prometheus has one `/metrics` scrape job per service with a 15-second
interval. Grafana provisioning in `infrastructure/grafana/provisioning/`
registers the in-network Prometheus datasource and loads
`infrastructure/grafana/dashboards/rag-service-overview.json`.

After `docker compose up --build -d`, open `http://localhost:3000`, sign in
with `admin` / `admin` for a fresh Grafana volume, and change the password when
prompted. Open **Dashboards → RAG Platform → RAG Service Overview** to view
request rate by service, p95 request latency, and request rate by method/status.
Prometheus is available at `http://localhost:9090`; each scrape target is the
corresponding service name on port `8000` and path `/metrics`.

## Reliability tests

Build the six application images, then run each focused test suite from the
repository root in its service image. Mount that service's tests read-only at
`/tests`, install `pytest==8.3.4` and `httpx==0.28.1` in the disposable
container, and run `PYTHONPATH=/app python -m pytest -p no:cacheprovider /tests -q`.
For example, the exact per-service invocation is:

```powershell
docker compose run --rm --no-deps `
  -v ".\services\api-gateway\tests:/tests:ro" `
  --entrypoint sh api-gateway -ec "pip install -q pytest==8.3.4 httpx==0.28.1 && PYTHONPATH=/app python -m pytest -p no:cacheprovider /tests -q"
```

Repeat with each service name and its corresponding `services\<service>\tests`
path. The README contains a PowerShell loop covering all six services.

The live-stack test is `tests/test_e2e_local_api.py` and is opted into only when
`RAG_E2E=1`; otherwise pytest reports an explicit skip. With Compose and Ollama
running, set `RAG_E2E=1`, optionally set `RAG_E2E_BASE_URL` (default
`http://localhost:8080`), `RAG_E2E_TIMEOUT_SECONDS` (default `300`), and
`RAG_E2E_POLL_INTERVAL_SECONDS` (default `2`) or
`RAG_E2E_REQUEST_TIMEOUT_SECONDS` (default `180`), then run
`python -m pytest tests\test_e2e_local_api.py -v`. It sends a unique synthetic
TXT upload, waits within the configured bound for completed/failed ingestion,
and validates answer facts and the source citation.

## RabbitMQ Contracts

Exchange:

- Name: `rag.documents`
- Type: `topic`
- Durability: durable
- Publisher confirmations: enabled
- Message content type: `application/json`

Routing:

| Routing key | Publisher | Purpose |
|---|---|---|
| `document.ingest.requested` | Ingestion | Start parsing and chunking |
| `document.ingest.processing` | Ingestion | Report an ingestion stage |
| `document.ingest.completed` | Ingestion | Report successful indexing |
| `document.ingest.failed` | Ingestion | Report a terminal or retryable failure |

Every event is a `RabbitMQEvent` and uses these envelope fields:

- `event_id`: UUID; unique per published event.
- `document_id`: UUID.
- `job_id`: UUID.
- `event_type`: exact routing-key value.
- `occurred_at`: RFC 3339 UTC timestamp.
- `schema_version`: `"1.0"`.
- `trace_id`: optional UUID propagated from the HTTP request or created by ingestion.
- `payload`: event-specific object described below.

Publishers set the AMQP `message_id` to `event_id`, `type` to `event_type`, and
`correlation_id` to `trace_id` when present. Retries publish a new event with a
new `event_id` but preserve `document_id`, `job_id`, and `trace_id`.

Payload contracts:

- `document.ingest.requested`: `original_object_key`, `filename`, `content_type`, `byte_size`, optional `sha256`.
- `document.ingest.processing`: `stage`, `progress` (`0..100`), optional `message`, `attempt`.
- `document.ingest.completed`: `chunk_count`, `indexed_count`, `collection`.
- `document.ingest.failed`: `stage`, `code`, `message`, `retryable`, `attempt`.

Queues and delivery:

| Queue | Binding | Consumer |
|---|---|---|
| `ingestion.document.requests` | `document.ingest.requested` | Ingestion worker |
| `ingestion.document.status` | `document.ingest.processing` | Status publisher/observer |
| `ingestion.document.status` | `document.ingest.completed` | Status publisher/observer |
| `ingestion.document.status` | `document.ingest.failed` | Status publisher/observer |

The durable dead-letter exchange is `rag.dlx` (type `topic`). Terminal failures and
poison messages route to `rag.documents.dlq` with routing key `document.dead-letter`.
Ingestion consumers use a prefetch of `10`, acknowledge only after durable state and
all outputs complete, and do not requeue by default. An automatic retry may use
RabbitMQ retry queues `rag.retry.5s`, `rag.retry.30s`, and `rag.retry.300s` with
TTL 5, 30, and 300 seconds respectively, then re-publish to the original routing key.
Maximum automatic attempts is `3`; attempt `3` publishes `document.ingest.failed`
with `retryable: false` and is routed to the DLQ.

Retry queues are durable and accept direct publishes from the ingestion consumer:
`rag.retry.5s` has TTL `5000` ms, `rag.retry.30s` has TTL `30000` ms, and
`rag.retry.300s` has TTL `300000` ms. Each queue has
`x-dead-letter-exchange=rag.documents` and no override
`x-dead-letter-routing-key`, so expiration re-publishes with the original routing key.
The dead-letter exchange `rag.dlx` is bound to `rag.documents.dlq` with key
`document.dead-letter`. Poison or terminal rejection publishes directly to
`rag.dlx` with that key.

The ingestion worker is idempotent by `(document_id, job_id)` and stage. A repeated
event must not duplicate object uploads, chunks, or Qdrant points. Consumers validate
`schema_version` and `event_type`; unsupported major versions are dead-lettered.

## Processing and Replacement Boundaries

- Parser format support belongs in the ingestion service.
- Embedding model selection belongs only in the embedding service.
- Vector database selection belongs behind the retrieval service's data adapter.
- Reranking is a separate synchronous or replaceable component.
- Generation model selection belongs in the LLM service.
- Source metadata format is shared by ingestion, retrieval, and LLM services.

## Planned Environment

| Component | Container address |
|---|---|
| API Gateway | `api-gateway:8000` |
| Ingestion | `ingestion-service:8000` |
| Embedding | `embedding-service:8000` |
| Retrieval | `retrieval-service:8000` |
| Reranking | `reranking-service:8000` |
| LLM | `llm-service:8000` |
| RabbitMQ | `rabbitmq:5672` |
| Qdrant | `qdrant:6333` |
| PostgreSQL | `postgres:5432` |
| Object storage | `minio:8333` |
| Redis | `redis:6379` |
| Ollama on Windows | `http://host.docker.internal:11434` |

## Object Storage Decision

The Compose stack uses SeaweedFS as an S3-compatible object-storage
implementation behind the `minio` service name, pinned by image digest for
repeatable startup. It persists its storage and
generated S3 credentials configuration in the named `minio-data` volume.
Compose creates that configuration at startup with owner-only file permissions
from `MINIO_ROOT_USER` and `MINIO_ROOT_PASSWORD`; only the object-store and
ingestion containers receive those values.

This keeps the application-facing S3 API and container replacement boundary
stable. A MinIO container can replace SeaweedFS later without changing
service API contracts, provided it exposes the same endpoint and credentials.
The `MINIO_ROOT_*` variable names are retained for compatibility with the
existing local `.env`; in this Compose setup they supply SeaweedFS S3 access
credentials, not MinIO server settings.
PostgreSQL and RabbitMQ apply initialization credentials when their named
volumes are first created. Updating `.env` alone does not rotate credentials
in already-initialized volumes.

## Implementation Status

- [x] Initial API and message contracts approved
- [x] API Gateway orchestration
- [x] Asynchronous ingestion and Qdrant indexing
- [x] Embedding workflow
- [x] Hybrid retrieval
- [x] Reranking
- [x] Grounded Ollama generation with source references
- [x] Infrastructure persistence configured with named volumes
- [x] Observability dashboards
- [x] Focused service tests
- [x] Manual end-to-end upload-to-answer smoke test
- [x] Opt-in automated end-to-end regression test

## Implemented MVP Behavior

- `POST /v1/documents` accepts `.pdf`, `.docx`, and `.txt` uploads and retains
  the stable external response fields `document_id`, `job_id`, and `status`.
- Originals are stored in the configured S3-compatible bucket under
  `originals/<document_id>/<filename>`.
- `GET /v1/documents/{document_id}` reads document metadata and lifecycle status
  from PostgreSQL. Status advances through parsing, cleaning, chunking,
  embedding and indexing before `completed`; failures report their stage.
- SHA-256 content hashing provides duplicate-upload deduplication.
- Text is cleaned and split with `INGESTION_CHUNK_SIZE` and
  `INGESTION_CHUNK_OVERLAP`; chunk text and metadata are persisted in PostgreSQL
  and vectors with source payloads are stored in Qdrant.
- RabbitMQ topic exchange `rag.documents` carries lifecycle events using routing
  keys and the versioned `document-ingest.v1.json` envelope.
- RabbitMQ queue `ingestion.document.requests` consumes `document.ingest.requested`,
  processes the original object asynchronously, and publishes processing,
  completed, or failed events. Retry and dead-letter queues are configured.
- The embedding service uses a configurable sentence-transformer model; its
  default is `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions).
- Retrieval combines Qdrant vector similarity with lexical keyword scoring over
  a bounded pool of up to 500 points. The reranking service currently uses a
  lexical scoring method (`lexical-v1`), not a cross-encoder model.
- The gateway sends retrieved and reranked evidence to the LLM service, which
  calls the Windows-hosted Ollama model and returns source references.
- The first end-to-end smoke test uploaded a TXT file, waited for completed
  indexing, and received the expected facts with a source citation.
- Configuration is environment-only. The ingestion service supports
  `POSTGRES_*`, `S3_*`/existing `MINIO_ROOT_*`, `RABBITMQ_*`, and
  `INGESTION_*`, `EMBEDDING_*`, and `QDRANT_*` variables.
