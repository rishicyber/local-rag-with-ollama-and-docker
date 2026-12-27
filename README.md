# RAG Platform

A modular, Docker Compose-based RAG platform. Application services and
infrastructure run in separate containers; Ollama runs natively on Windows.
See [DESIGN.md](DESIGN.md) for service boundaries and the Compose topology.

## Prerequisites

- Docker Desktop with the WSL2 backend and Linux containers enabled.
- Ollama installed and running on Windows.
- The generation model available in Ollama:

  ```powershell
  ollama pull qwen2.5-coder:3b
  ```
- Internet access on first startup to download the embedding model. Compose
  persists the downloaded model in the `embedding-model-cache` volume.

## Configure and start

Copy the template and replace each `replace-with-generated-hex-secret` value
with a different random hexadecimal secret before starting. The object-store
access key and secret must contain only letters and numbers because SeaweedFS
uses them to generate its local S3 credentials file.

```powershell
Copy-Item .env.example .env
```

For example, generate a 32-byte (64 hexadecimal character) secret in
PowerShell, and repeat for each password:

```powershell
$bytes = New-Object byte[] 32
$rng = [Security.Cryptography.RandomNumberGenerator]::Create()
$rng.GetBytes($bytes)
[BitConverter]::ToString($bytes).Replace('-', '').ToLowerInvariant()
$rng.Dispose()
```

Set `POSTGRES_PASSWORD`, `MINIO_ROOT_PASSWORD`, and `RABBITMQ_DEFAULT_PASS` in
`.env` to separate generated values. `.env` is ignored by Git. Compose passes
each credential only to the service that needs it; do not commit `.env` or
publish it in logs. `MINIO_ROOT_USER` is used as SeaweedFS's S3 access key.
PostgreSQL and RabbitMQ initialize users when their data volumes are first
created; changing `.env` later does not rotate credentials inside existing
volumes. Rotate those credentials in the services or reset the local volumes
before changing them.

```powershell
docker compose config --quiet
docker compose up --build -d
docker compose ps
```

Compose waits for RabbitMQ, PostgreSQL, Qdrant, the S3-compatible store, and the
embedding model to be ready before starting dependent services. The gateway
waits for ingestion, retrieval, reranking, and LLM services.

## Endpoints and networking

Published development ports bind to `127.0.0.1` on the Windows host:

| Component | Host address | Container address |
|---|---|---|
| API Gateway | `http://localhost:8080/docs` | `api-gateway:8000` |
| RabbitMQ AMQP / management | `localhost:5672` / `http://localhost:15672` | `rabbitmq:5672` |
| Qdrant | `http://localhost:6333/dashboard` | `qdrant:6333` |
| S3-compatible object storage | `http://localhost:9000` | `minio:8333` |
| PostgreSQL | `localhost:5432` | `postgres:5432` |
| Redis | `localhost:6379` | `redis:6379` |
| Prometheus | `http://localhost:9090` | `prometheus:9090` |
| Grafana | `http://localhost:3000` | `grafana:3000` |

Each of the six API services exposes Prometheus metrics at its container-local
`/metrics` endpoint. Prometheus scrapes these endpoints every 15 seconds. Grafana
is provisioned with the Prometheus datasource and the **RAG Platform / RAG
Service Overview** dashboard, which shows service request rates and p95 latency.
Open `http://localhost:3000`, sign in with `admin` / `admin` on a fresh Grafana
volume, and set a new password when prompted. The dashboard is available under
the **RAG Platform** folder; no datasource or dashboard import is required.

Compose's default network provides service-name DNS; containers must use the
container addresses in the table, not `localhost` or host-published ports.
Only the gateway and development infrastructure ports are published. The
LLM service reaches Windows-hosted Ollama at
`http://host.docker.internal:11434`; Ollama is not a Compose service.

## Verify startup and Ollama access

```powershell
docker compose ps
docker compose exec llm-service python -c "import urllib.request; print(urllib.request.urlopen('http://host.docker.internal:11434/api/tags', timeout=5).status)"
```

The first command should show infrastructure and application services as
healthy/running. The second prints HTTP status `200` if the Ollama API is
reachable from a container. This was verified from the Windows host at
`http://localhost:11434/api/tags`; the container-side check confirms Docker
Desktop host access. If it fails, start Ollama on Windows and check Docker
Desktop's host networking. Do not set the container's Ollama URL to
`localhost`.

## Upload a document and ask a question

Upload a PDF, DOCX, or TXT file. The API returns a document and job ID while
parsing, chunking, embedding, and indexing continue asynchronously:

```powershell
$documentPath = "C:\path\to\document.pdf"
$upload = curl.exe -sS `
  -F "file=@$documentPath" `
  "http://localhost:8080/api/v1/documents" | ConvertFrom-Json

$upload
```

Poll its status until it is `completed`:

```powershell
Invoke-RestMethod `
  -Uri "http://localhost:8080/api/v1/documents/$($upload.document_id)" `
  -Method Get
```

Then ask a question and inspect the returned `sources` citations:

```powershell
$body = @{
  question = "What are the main points in this document?"
  filters = @{}
  top_k = 10
} | ConvertTo-Json

Invoke-RestMethod `
  -Uri "http://localhost:8080/api/v1/questions" `
  -Method Post `
  -ContentType "application/json" `
  -Body $body
```

The first query uses local document content only when retrieval finds matching
chunks. If ingestion fails, inspect the document's `error` field and the
service logs with `docker compose logs ingestion-service`.

## Reliability checks

Build the service images, then run each focused test suite from the repository
root in its own service image. The tests are mounted read-only; pytest and
`httpx` are installed only in the disposable test container:

```powershell
docker compose build api-gateway ingestion-service embedding-service retrieval-service reranking-service llm-service
$testCommand = 'pip install --disable-pip-version-check -q pytest==8.3.4 httpx==0.28.1 && PYTHONPATH=/app python -m pytest -p no:cacheprovider /tests -q'
foreach ($service in @("api-gateway", "ingestion-service", "embedding-service", "retrieval-service", "reranking-service", "llm-service")) {
  docker compose run --rm --no-deps `
    -v ".\services\$service\tests:/tests:ro" `
    --entrypoint sh $service -ec $testCommand
  if ($LASTEXITCODE -ne 0) { throw "$service tests failed" }
}
```

The live end-to-end test is deliberately opt-in. It requires a running,
healthy local Compose stack and reachable Ollama/model. Without `RAG_E2E=1` it
reports an explicit skip; it does not send requests to a server by default.
Enable it in PowerShell with:

```powershell
python -m pip install -r tests\requirements.txt
$env:RAG_E2E = "1"
$env:RAG_E2E_BASE_URL = "http://localhost:8080"
$env:RAG_E2E_TIMEOUT_SECONDS = "300"
$env:RAG_E2E_POLL_INTERVAL_SECONDS = "2"
$env:RAG_E2E_REQUEST_TIMEOUT_SECONDS = "180"
python -m pytest tests\test_e2e_local_api.py -v
```

It uploads an in-memory TXT with per-run unique facts, polls ingestion until
completion or failure, then checks the generated answer and citation. You can
override the API URL, ingestion timeout, poll interval, and individual request
timeout with the environment variables shown above. Clear the opt-in when finished with
`Remove-Item Env:\RAG_E2E`.

This is an initial local MVP, not a production-ready deployment. PDF text
extraction does not perform OCR on scanned pages. Keyword retrieval scans a
bounded candidate pool, and reranking currently uses a lexical scoring method.

## Persistence and lifecycle

RabbitMQ, Qdrant, PostgreSQL, SeaweedFS/S3, Redis, Prometheus, and Grafana use
named volumes. Data survives `docker compose down`:

```powershell
docker compose down
docker compose up -d
```

To remove all Compose-managed data and the generated S3 credentials file:

```powershell
docker compose down -v
```

`down -v` permanently deletes the named-volume data. Back up anything needed
before resetting. The S3-compatible service writes its credentials file with
owner-only permissions inside its persistent data volume at startup.
