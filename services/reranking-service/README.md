# Reranking Service

Reorders retrieval candidates using a deterministic lexical reranker. The score
combines text cosine similarity, query-term coverage, original retrieval score,
and exact phrase overlap. `RERANKING_MODEL` is used as the reported model name;
the default is `lexical-v1`.

Environment variables:

- `RERANKING_MODEL` (default `lexical-v1`)
