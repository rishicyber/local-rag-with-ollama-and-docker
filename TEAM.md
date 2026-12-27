# RAG Platform Implementation Team

This team follows a single-project, cross-functional structure: each role owns a
clear service boundary and no role bypasses shared contracts.

## Team Roles

| Role | Accountable scope | Primary paths |
|---|---|---|
| Architect / Contract Lead | API contracts, event schemas, data ownership, service boundaries | `DESIGN.md`, `shared/schemas/`, `docker-compose.yml` |
| Ingestion Engineer | Upload handling, parsing, chunking, object storage, metadata and status | `services/ingestion-service/` |
| Embedding & Index Engineer | Embedding API and Qdrant indexing | `services/embedding-service/`, `shared/schemas/` |
| Retrieval & Reranking Engineer | Hybrid search, metadata filters, reranking and source assembly | `services/retrieval-service/`, `services/reranking-service/` |
| Generation Engineer | Prompt construction, Ollama integration, citations and failures | `services/llm-service/` |
| Platform Engineer | Compose, RabbitMQ, PostgreSQL, S3 storage, networking and health checks | `docker-compose.yml`, `infrastructure/` |
| Reliability & Test Engineer | Integration tests, failure cases, idempotency and observability | `tests/`, `infrastructure/prometheus/` |

## Execution Order

1. Architect finalizes versioned shared contracts.
2. Ingestion and Platform Engineers prepare the upload and infrastructure foundation.
3. Embedding & Index Engineer implements document and query embeddings.
4. Retrieval & Reranking Engineer implements search and source assembly.
5. Generation Engineer completes grounded Ollama answers.
6. Reliability & Test Engineer verifies the complete workflow.

## Handoff Rules

- HTTP endpoints and RabbitMQ event fields are versioned under `shared/schemas/`.
- Each service owns its Dockerfile, dependencies and runtime configuration.
- A service replacement must preserve its external contract.
- No service reads another service's database or object bucket layout directly.
- Failures propagate with consistent HTTP or event statuses.
- A role updates `DESIGN.md` when implementation changes a contract or ownership rule.

## Milestones

### M1: Document Ingestion

- Upload PDF, DOCX or TXT through the gateway.
- Store the original file.
- Persist document and job status.
- Publish ingestion events.
- Parse, clean and chunk document text.

### M2: Embedding and Indexing

- Accept chunk and query embed requests.
- Use one embedding model per collection.
- Store chunk vectors and source metadata in Qdrant.

### M3: Retrieval and Generation

- Run hybrid retrieval and reranking.
- Construct a grounded prompt.
- Call Ollama.
- Return an answer and source references.

### M4: Reliability

- Retry and dead-letter failures.
- Make ingestion idempotent.
- Validate health, metrics and logs.
- Run end-to-end integration tests.
