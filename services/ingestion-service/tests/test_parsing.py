from io import BytesIO

from docx import Document

from app.parsing import chunk_text, clean_text, parse_document
from app.processing import duplicate_job_action, retry_action, validate_embed_result
from uuid import uuid4


def test_txt_parsing_and_cleaning():
    content = b"First line\r\n\r\n   Second line\x0c"
    text = parse_document("notes.txt", content)
    assert text == "First line\n\nSecond line"
    assert clean_text("  hello \n\n\n world  ") == "hello\n\nworld"


def test_chunk_text_overlap_and_boundaries():
    chunks = chunk_text("abcdefghijk", chunk_size=5, chunk_overlap=2)
    assert chunks == ["abcde", "defgh", "ghijk"]


def test_chunk_text_rejects_invalid_overlap():
    try:
        chunk_text("text", chunk_size=4, chunk_overlap=4)
    except ValueError:
        return
    raise AssertionError("invalid overlap should raise")


def test_docx_parsing():
    buffer = BytesIO()
    document = Document()
    document.add_heading("Title", level=1)
    document.add_paragraph("A DOCX paragraph.")
    document.save(buffer)

    text = parse_document("document.docx", buffer.getvalue())
    assert "Title" in text
    assert "A DOCX paragraph." in text


def test_duplicate_job_action_and_reprocessing():
    assert duplicate_job_action("failed") == "reprocess"
    assert duplicate_job_action("completed") == "reuse"
    assert duplicate_job_action("processing") == "reuse"
    assert duplicate_job_action("accepted") == "reuse"


def test_retry_limit():
    assert retry_action(1) == "retry"
    assert retry_action(2) == "retry"
    assert retry_action(3) == "dead-letter"


def test_embedding_result_request_id_and_dimensions():
    request_id = uuid4()
    embeddings, dimensions = validate_embed_result(
        {
            "request_id": str(request_id),
            "embeddings": [[0.1, 0.2], [0.3, 0.4]],
            "model": "test-model",
            "dimensions": 2,
        },
        request_id,
        2,
    )
    assert embeddings == [[0.1, 0.2], [0.3, 0.4]]
    assert dimensions == 2


def test_embedding_result_rejects_mismatches():
    request_id = uuid4()
    try:
        validate_embed_result(
            {"request_id": str(uuid4()), "embeddings": [[0.1]], "dimensions": 1},
            request_id,
            1,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("request_id mismatch should fail")

    try:
        validate_embed_result(
            {"request_id": str(request_id), "embeddings": [[0.1]], "dimensions": 1},
            request_id,
            2,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("embedding count mismatch should fail")
