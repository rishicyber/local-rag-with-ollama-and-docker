import asyncpg


DOCUMENTS_DDL = """
CREATE TABLE IF NOT EXISTS documents (
    document_id UUID PRIMARY KEY,
    job_id UUID NOT NULL,
    filename TEXT NOT NULL,
    content_type TEXT,
    extension TEXT NOT NULL,
    byte_size BIGINT NOT NULL,
    sha256 TEXT UNIQUE NOT NULL,
    object_key TEXT NOT NULL,
    status TEXT NOT NULL,
    error TEXT,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_documents_status ON documents(status);

CREATE TABLE IF NOT EXISTS ingestion_jobs (
    job_id UUID PRIMARY KEY,
    document_id UUID NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
    status TEXT NOT NULL,
    error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS document_chunks (
    document_id UUID NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
    job_id UUID NOT NULL,
    chunk_id UUID NOT NULL,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    page_start INTEGER,
    page_end INTEGER,
    PRIMARY KEY (document_id, chunk_index),
    UNIQUE (chunk_id)
);

ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS chunk_id UUID;
ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS page_start INTEGER;
ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS page_end INTEGER;
"""


async def connect(settings):
    pool = await asyncpg.create_pool(
        host=settings.postgres_host,
        port=settings.postgres_port,
        database=settings.postgres_db,
        user=settings.postgres_user,
        password=settings.postgres_password,
        min_size=1,
        max_size=10,
        command_timeout=30,
    )
    async with pool.acquire() as connection:
        await connection.execute(DOCUMENTS_DDL)
    return pool
