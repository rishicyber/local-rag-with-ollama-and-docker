import math
import os
import time
from uuid import uuid4

import httpx
import pytest


pytestmark = pytest.mark.skipif(
    os.getenv("RAG_E2E") != "1",
    reason="Opt-in live-stack test; set RAG_E2E=1 to run it.",
)


def test_upload_ingest_and_answer_with_citation():
    base_url = os.getenv("RAG_E2E_BASE_URL", "http://localhost:8080").rstrip("/")
    timeout_seconds = float(os.getenv("RAG_E2E_TIMEOUT_SECONDS", "300"))
    poll_interval_seconds = float(os.getenv("RAG_E2E_POLL_INTERVAL_SECONDS", "2"))
    request_timeout_seconds = float(os.getenv("RAG_E2E_REQUEST_TIMEOUT_SECONDS", "180"))
    if any(
        not math.isfinite(value) or value <= 0
        for value in (timeout_seconds, poll_interval_seconds, request_timeout_seconds)
    ):
        pytest.fail(
            "RAG_E2E_TIMEOUT_SECONDS, RAG_E2E_POLL_INTERVAL_SECONDS, and "
            "RAG_E2E_REQUEST_TIMEOUT_SECONDS must be finite and positive"
        )

    unique_id = uuid4().hex[:12]
    project = f"Project Nightjar {unique_id}"
    archive_token = f"amber-kite-{unique_id}"
    launch_color = f"indigo-{unique_id}"
    filename = f"rag-e2e-{unique_id}.txt"
    content = (
        f"{project} archive token: {archive_token}. "
        f"{project} launch color: {launch_color}.\n"
    )

    with httpx.Client(base_url=base_url, timeout=request_timeout_seconds) as client:
        upload = client.post(
            "/api/v1/documents",
            files={"file": (filename, content.encode("utf-8"), "text/plain")},
        )
        assert upload.status_code == 202, upload.text
        document_id = upload.json()["document_id"]

        deadline = time.monotonic() + timeout_seconds
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                pytest.fail(
                    f"Document ingestion did not complete within {timeout_seconds:g}s"
                )
            status_response = client.get(
                f"/api/v1/documents/{document_id}",
                timeout=min(request_timeout_seconds, remaining),
            )
            assert status_response.status_code == 200, status_response.text
            status = status_response.json()
            if status["status"] == "completed":
                break
            if status["status"] == "failed":
                pytest.fail(f"Document ingestion failed: {status.get('error')}")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                pytest.fail(
                    f"Document ingestion did not complete within {timeout_seconds:g}s; "
                    f"last status: {status['status']}"
                )
            time.sleep(min(poll_interval_seconds, remaining))

        answer_response = client.post(
            "/api/v1/questions",
            json={
                "question": (
                    f"What are the archive token and launch color for {project}? "
                    "Return both exact values."
                ),
                "top_k": 10,
            },
        )
        assert answer_response.status_code == 200, answer_response.text
        result = answer_response.json()
        answer = result["answer"].casefold()
        assert archive_token.casefold() in answer
        assert launch_color.casefold() in answer
        assert any(
            source.get("filename") == filename
            and archive_token in source.get("text_excerpt", "")
            and launch_color in source.get("text_excerpt", "")
            for source in result.get("sources", [])
        ), f"Expected a citation to {filename} containing both synthetic facts"
