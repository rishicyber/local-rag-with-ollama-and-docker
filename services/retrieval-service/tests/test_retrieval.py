import asyncio
from uuid import uuid4

from app.main import RetrieveRequest, retrieve
import app.main as main


class FakeResponse:
    status_code = 200
    text = ""

    def __init__(self, body):
        self.body = body

    def json(self):
        return self.body


class FakeClient:
    def __init__(self, *args, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def post(self, url, **kwargs):
        if url.endswith("/v1/embed"):
            return FakeResponse({
                "schema_version": "1.0",
                "request_id": str(kwargs["json"]["request_id"]),
                "embeddings": [[0.1, 0.2, 0.3]],
                "model": "test-model",
                "dimensions": 3,
            })
        if url.endswith("/points/search"):
            return FakeResponse({"result": [{
                "id": "1",
                "score": 0.8,
                "payload": {
                    "document_id": str(uuid4()),
                    "filename": "guide.txt",
                    "chunk_id": str(uuid4()),
                    "chunk_index": 0,
                    "text": "The retrieval guide explains hybrid search.",
                    "page_start": 1,
                },
            }]})
        if url.endswith("/points/scroll"):
            return FakeResponse({"result": {"points": []}})
        raise AssertionError(url)


def test_retrieve_merges_contract_candidate(monkeypatch):
    monkeypatch.setattr(main.httpx, "AsyncClient", FakeClient)
    request_id = uuid4()
    request = RetrieveRequest(
        request_id=request_id,
        question="hybrid search",
        filters={"filename": "guide.txt"},
        top_k=5,
    )
    result = asyncio.run(retrieve(request))
    assert result.request_id == request_id
    assert len(result.candidates) == 1
    assert result.candidates[0].chunk.metadata.filename == "guide.txt"
    assert result.candidates[0].vector_score == 0.8
    assert result.candidates[0].score >= 0
