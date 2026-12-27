import time

from fastapi.testclient import TestClient

from app import main


class Matrix(list):
    def tolist(self):
        return list(self)


class FakeModel:
    def __init__(self, delay: float = 0) -> None:
        self.delay = delay
        self.calls: list[tuple[list[str], dict[str, object]]] = []

    def get_sentence_embedding_dimension(self) -> int:
        return 3

    def encode(self, texts: list[str], **kwargs: object) -> Matrix:
        self.calls.append((texts, kwargs))
        if self.delay:
            time.sleep(self.delay)
        return Matrix([[0.6, 0.8, 0.0] for _ in texts])


def _request(inputs: list[str], **extra: object) -> dict[str, object]:
    return {
        "schema_version": "1.0",
        "request_id": "5b60544e-0ccd-4c0d-944d-415df91a0d4d",
        "input_type": "document",
        "inputs": inputs,
        **extra,
    }


def test_document_and_query_use_same_dense_model(monkeypatch) -> None:
    fake_model = FakeModel()
    monkeypatch.setattr(main, "load_model", lambda settings: (fake_model, 3))

    with TestClient(main.app) as client:
        document = client.post("/v1/embed", json=_request(["a document chunk"]))
        query = client.post(
            "/v1/embed",
            json={
                **_request(["a search question"]),
                "input_type": "query",
            },
        )

        assert client.get("/health").status_code == 200
        assert client.get("/ready").json() == {
            "status": "ready",
            "service": "embedding",
            "model": main.DEFAULT_MODEL,
            "dimensions": 3,
        }
        for response in (document, query):
            assert response.status_code == 200
            result = response.json()
            assert result["request_id"] == "5b60544e-0ccd-4c0d-944d-415df91a0d4d"
            assert result["schema_version"] == "1.0"
            assert result["model"] == main.DEFAULT_MODEL
            assert result["dimensions"] == 3
            assert result["embeddings"] == [[0.6, 0.8, 0.0]]
        assert len(fake_model.calls) == 2
        assert all(call[1]["normalize_embeddings"] is True for call in fake_model.calls)


def test_model_initialization_failure_is_explicit_and_not_ready(monkeypatch) -> None:
    def fail_loading(_settings):
        raise OSError("model files unavailable")

    monkeypatch.setattr(main, "load_model", fail_loading)
    with TestClient(main.app) as client:
        readiness = client.get("/ready")
        response = client.post("/v1/embed", json=_request(["query"]))

    assert readiness.status_code == 503
    assert "model initialization failed" in readiness.json()["detail"]
    assert "model files unavailable" in readiness.json()["detail"]
    assert response.status_code == 503


def test_request_limits_and_model_mismatch_are_rejected(monkeypatch) -> None:
    fake_model = FakeModel()
    monkeypatch.setenv("EMBEDDING_MAX_INPUTS", "1")
    monkeypatch.setattr(main, "load_model", lambda _settings: (fake_model, 3))

    with TestClient(main.app) as client:
        too_many = client.post("/v1/embed", json=_request(["one", "two"]))
        wrong_model = client.post(
            "/v1/embed",
            json=_request(["text"], model="some-other-model"),
        )

    assert too_many.status_code == 413
    assert wrong_model.status_code == 422
    assert not fake_model.calls


def test_individual_and_aggregate_character_limits_are_enforced(monkeypatch) -> None:
    fake_model = FakeModel()
    monkeypatch.setenv("EMBEDDING_MAX_INPUT_CHARACTERS", "3")
    monkeypatch.setenv("EMBEDDING_MAX_TOTAL_INPUT_CHARACTERS", "3")
    monkeypatch.setattr(main, "load_model", lambda _settings: (fake_model, 3))

    with TestClient(main.app) as client:
        oversized_input = client.post("/v1/embed", json=_request(["four"]))
        oversized_batch = client.post("/v1/embed", json=_request(["ab", "cd"]))

    assert oversized_input.status_code == 413
    assert oversized_batch.status_code == 413
    assert not fake_model.calls


def test_inference_timeout_returns_gateway_timeout(monkeypatch) -> None:
    fake_model = FakeModel(delay=0.1)
    monkeypatch.setenv("EMBEDDING_TIMEOUT_SECONDS", "0.01")
    monkeypatch.setattr(main, "load_model", lambda _settings: (fake_model, 3))

    with TestClient(main.app) as client:
        response = client.post("/v1/embed", json=_request(["slow input"]))
        time.sleep(0.15)

    assert response.status_code == 504
    assert "timed out" in response.json()["detail"]
    assert len(fake_model.calls) == 1
