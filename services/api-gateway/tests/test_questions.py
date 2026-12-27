import sys
from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient
import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app.main as main


def make_candidate():
    document_id = uuid4()
    chunk_id = uuid4()
    return {
        "chunk": {
            "chunk_id": str(chunk_id),
            "document_id": str(document_id),
            "text": "Evidence text",
            "metadata": {
                "document_id": str(document_id),
                "filename": "evidence.txt",
                "chunk_id": str(chunk_id),
                "chunk_index": 0,
            },
        },
        "score": 0.8,
    }


def test_question_orchestration_sequences_calls_and_preserves_request_id(monkeypatch):
    calls = []
    candidate = make_candidate()
    request_id_holder = {}

    class MockClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url, json):
            calls.append((url, json))
            request_id = json["request_id"]
            request_id_holder.setdefault("value", request_id)
            assert request_id_holder["value"] == request_id
            if url.endswith("/v1/retrieve"):
                return httpx.Response(200, json={
                    "schema_version": "1.0",
                    "request_id": request_id,
                    "candidates": [candidate],
                })
            if url.endswith("/v1/rerank"):
                return httpx.Response(200, json={
                    "schema_version": "1.0",
                    "request_id": request_id,
                    "candidates": [candidate],
                    "model": "reranker",
                })
            return httpx.Response(200, json={
                "schema_version": "1.0",
                "request_id": request_id,
                "answer": "Grounded answer",
                "sources": [{
                    "document_id": candidate["chunk"]["document_id"],
                    "filename": "evidence.txt",
                    "chunk_id": candidate["chunk"]["chunk_id"],
                    "chunk_index": 0,
                    "text_excerpt": "Evidence text",
                }],
                "model": "ollama-model",
            })

    monkeypatch.setattr(main.httpx, "AsyncClient", MockClient)
    response = TestClient(main.app).post("/api/v1/questions", json={
        "question": "What is evidence?",
        "filters": {},
        "top_k": 20,
    })

    assert response.status_code == 200
    assert [url.rsplit("/", 1)[-1] for url, _ in calls] == ["retrieve", "rerank", "generate"]
    assert response.json()["answer"] == "Grounded answer"


def test_question_propagates_downstream_error(monkeypatch):
    class MockClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url, json):
            return httpx.Response(503, json={
                "schema_version": "1.0",
                "code": "RETRIEVAL_BUSY",
                "message": "Retrieval is busy",
                "retryable": True,
                "details": {},
            })

    monkeypatch.setattr(main.httpx, "AsyncClient", MockClient)
    response = TestClient(main.app).post("/api/v1/questions", json={
        "question": "What happened?",
    })

    assert response.status_code == 502
    assert response.json()["code"] == "RETRIEVAL_BUSY"
