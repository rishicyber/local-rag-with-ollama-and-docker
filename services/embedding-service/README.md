# Embedding Service

The service encodes document chunks and queries with the same configured
Sentence Transformers model. It returns normalized dense vectors; the default
`sentence-transformers/all-MiniLM-L6-v2` model produces 384-dimensional vectors.
Document and query inputs use the same encoder and model to keep indexed and
query vectors compatible.

## API

- `GET /health` is a liveness check.
- `GET /ready` (also `/readiness`) returns the loaded model and dimensions, or
  HTTP 503 with the model initialization error.
- `POST /v1/embed` accepts the shared `EmbedRequest` contract (`schema_version`,
  UUID `request_id`, `input_type` of `document` or `query`, and a non-empty
  `inputs` list). It returns `EmbedResult` with the same request ID, vectors,
  configured model, and dimensions.

The optional request `model` must match the configured model. Invalid or
unavailable models are never replaced with placeholder vectors. Initialization
errors are logged, readiness remains unhealthy, and embedding requests return
HTTP 503. Inference failures return HTTP 500; an inference exceeding its
configured wait timeout returns HTTP 504. Since Python cannot forcibly stop a
model call already running in a worker thread, timed-out inference may finish
in the background; calls remain serialized until that worker completes.

Requests contain 1–256 inputs, each between 1 and 100,000 characters, with
configurable lower limits and a default aggregate limit of 1,000,000 characters.
Blank inputs are rejected. Input limits are applied before model inference.

## Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Hugging Face/Sentence Transformers model identifier or local model path. |
| `EMBEDDING_DEVICE` | `cpu` | Inference device: `cpu`, `cuda`, or `mps`. The Docker image installs CPU-only PyTorch. |
| `EMBEDDING_BATCH_SIZE` | `32` | Internal model encoding batch size. |
| `EMBEDDING_MAX_INPUTS` | `256` | Maximum inputs per API request (cannot exceed the shared contract limit). |
| `EMBEDDING_MAX_INPUT_CHARACTERS` | `100000` | Maximum characters in any one input (cannot exceed the schema bound). |
| `EMBEDDING_MAX_TOTAL_INPUT_CHARACTERS` | `1000000` | Maximum combined characters per request. |
| `EMBEDDING_TIMEOUT_SECONDS` | `60` | Maximum time the API waits for a batch before returning HTTP 504. |
| `EMBEDDING_STARTUP_TIMEOUT_SECONDS` | `600` | Maximum wait for model initialization before readiness reports failure. |
| `HF_HOME` | Hugging Face default | Hugging Face model cache location. Set it to a persistent volume to retain downloaded model files. |

The model is downloaded when the service starts unless it is already cached.
The first startup therefore requires access to Hugging Face (or a mounted local
model/cache); the Docker build itself does not download model weights. Model
download or load failures are reported through logs and `/ready`.

## Build and tests

From this directory:

```sh
docker build -t embedding-service .
docker build --target test -t embedding-service-test .
docker run --rm embedding-service-test
```

The Docker build installs CPU-only PyTorch and can be built independently of
the rest of the platform.
