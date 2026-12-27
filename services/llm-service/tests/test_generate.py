import sys
from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient
import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app.main as main


def candidate():
    return {
        "chunk": {
            "chunk_id": str(uuid4()),
            "document_id": str(uuid4()),
            "text": "The contract timeout is 30 seconds.",
            "metadata": {
                "document_id": str(uuid4()),
                "filename": "contract.txt",
                "chunk_id": str(uuid4()),
                "chunk_index": 0,
                "page_start": 1,
                "page_end": 1,
            },
        },
        "score": 0.9,
    }


def test_generate_parses_ollama_response_and_returns_sources(monkeypatch):
    request_id = uuid4()

    class MockClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url, json):
            assert url.endswith("/api/generate")
            assert json["model"] == main.OLLAMA_MODEL
            assert "[1]" in json["prompt"]
            assert "contract.txt" in json["prompt"]
            return httpx.Response(200, json={"response": "The timeout is 30 seconds. [1]"})

    monkeypatch.setattr(main.httpx, "AsyncClient", MockClient)
    response = TestClient(main.app).post("/v1/generate", json={
        "request_id": str(request_id),
        "question": "What is the timeout?",
        "context": [candidate()],
    })

    assert response.status_code == 200
    body = response.json()
    assert body["request_id"] == str(request_id)
    assert body["answer"] == "The timeout is 30 seconds. [1]"
    assert body["sources"][0]["filename"] == "contract.txt"


def test_generate_no_context_does_not_call_ollama(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("Ollama must not be called without context")

    monkeypatch.setattr(main.httpx, "AsyncClient", unexpected)
    request_id = uuid4()
    response = TestClient(main.app).post("/v1/generate", json={
        "request_id": str(request_id),
        "question": "Unknown question",
        "context": [],
    })

    assert response.status_code == 200
    assert "enough retrieved context" in response.json()["answer"]
    assert response.json()["sources"] == []
