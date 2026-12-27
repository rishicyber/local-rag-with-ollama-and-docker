# Retrieval Service

Calls the embedding service's `POST /v1/embed` endpoint for query vectors, then
performs Qdrant dense search and merges it with a local BM25-style keyword score
over the filtered Qdrant payload pool.

Environment variables:

- `QDRANT_URL` (default `http://qdrant:6333`)
- `QDRANT_COLLECTION` (default `documents`)
- `QDRANT_API_KEY` (optional)
- `EMBEDDING_SERVICE_URL` (default `http://embedding-service:8000`)
- `EMBEDDING_MODEL` (optional; forwarded to embedding)
- `EMBEDDING_DIMENSIONS` (optional; rejects mismatched vectors)
- `RETRIEVAL_TIMEOUT_SECONDS` (default `30`)
- `QDRANT_TIMEOUT_SECONDS` (default `15`)
- `KEYWORD_POOL_LIMIT` (default `500`)

Payload fields expected on Qdrant points: `document_id`, `filename`,
`chunk_id`, `chunk_index`, `text`, and optional `page_start`, `page_end`,
`section`, and `sha256`.
