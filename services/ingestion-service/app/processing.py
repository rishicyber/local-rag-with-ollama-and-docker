from uuid import UUID


def duplicate_job_action(status: str) -> str:
    return "reprocess" if status == "failed" else "reuse"


def retry_action(attempt: int) -> str:
    return "retry" if attempt < 3 else "dead-letter"


def validate_embed_result(result: dict, request_id: UUID, chunk_count: int) -> tuple[list[list[float]], int]:
    if str(result.get("request_id")) != str(request_id):
        raise ValueError("Embedding response request_id mismatch")
    embeddings = result.get("embeddings")
    dimensions = result.get("dimensions")
    if not isinstance(embeddings, list) or len(embeddings) != chunk_count:
        raise ValueError("Embedding count mismatch")
    if not isinstance(dimensions, int) or dimensions <= 0:
        raise ValueError("Invalid embedding dimensions")
    return embeddings, dimensions
