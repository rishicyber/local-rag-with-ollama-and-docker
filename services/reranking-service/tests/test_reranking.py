from uuid import uuid4

from app.main import RerankRequest, rerank


def candidate(chunk_text: str, chunk_index: int, score: float):
    from app.main import Chunk, ChunkMetadata, RetrieveCandidate
    document_id = uuid4()
    chunk_id = uuid4()
    return RetrieveCandidate(
        chunk=Chunk(
            chunk_id=chunk_id,
            document_id=document_id,
            text=chunk_text,
            metadata=ChunkMetadata(
                document_id=document_id,
                filename="test.txt",
                chunk_id=chunk_id,
                chunk_index=chunk_index,
            ),
        ),
        score=score,
        vector_score=score,
        keyword_score=0.1,
    )


def test_rerank_orders_relevant_candidate_first():
    request = RerankRequest(
        request_id=uuid4(),
        question="hybrid vector keyword retrieval",
        candidates=[
            candidate("Cooking pasta recipes", 0, 0.9),
            candidate("Hybrid retrieval combines vector and keyword search", 1, 0.4),
        ],
        top_k=1,
    )
    result = rerank(request)
    assert len(result.candidates) == 1
    assert "Hybrid retrieval" in result.candidates[0].chunk.text
    assert result.model
