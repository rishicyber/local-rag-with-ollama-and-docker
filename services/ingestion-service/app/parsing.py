import io
import re
from pathlib import Path

from docx import Document
from PyPDF2 import PdfReader


ALLOWED_SUFFIXES = {".pdf", ".docx", ".txt"}


def extension_for(filename: str) -> str:
    return Path(filename or "").suffix.lower()


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x0c", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" +\n", "\n", text)
    text = re.sub(r"(?m)^ +", "", text)
    text = re.sub(r"\n[ \t]*\n+", "\n\n", text)
    return text.strip()


def parse_document(filename: str, content: bytes) -> str:
    suffix = extension_for(filename)
    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(content))
        text = "\n".join((page.extract_text() or "") for page in reader.pages)
    elif suffix == ".docx":
        document = Document(io.BytesIO(content))
        paragraphs = [paragraph.text for paragraph in document.paragraphs]
        for table in document.tables:
            paragraphs.extend(" | ".join(cell.text for cell in row.cells) for row in table.rows)
        text = "\n".join(paragraphs)
    elif suffix == ".txt":
        text = content.decode("utf-8-sig", errors="replace")
    else:
        raise ValueError(f"Unsupported document type: {suffix or 'unknown'}")
    return clean_text(text)


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk overlap must be non-negative and smaller than chunk size")
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = end - chunk_overlap
    return chunks
