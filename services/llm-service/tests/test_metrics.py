import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app.main as main


def test_metrics_exposes_prometheus_http_metrics():
    client = TestClient(main.app)
    assert client.get("/openapi.json").status_code == 200
    response = client.get("/metrics")

    assert response.status_code == 200
    assert "http_requests_total" in response.text
    assert "http_request_duration_seconds_bucket" in response.text
