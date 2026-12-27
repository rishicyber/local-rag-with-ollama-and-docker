import os


def env(name: str, default: str = "") -> str:
    value = os.getenv(name)
    return value if value not in (None, "") else default


class Settings:
    postgres_host = env("POSTGRES_HOST", "postgres")
    postgres_port = int(env("POSTGRES_PORT", "5432"))
    postgres_db = env("POSTGRES_DB", "rag")
    postgres_user = env("POSTGRES_USER", "rag")
    postgres_password = env("POSTGRES_PASSWORD", "")

    s3_endpoint = env("S3_ENDPOINT", "http://minio:8333")
    s3_access_key = env("S3_ACCESS_KEY", env("MINIO_ROOT_USER", ""))
    s3_secret_key = env("S3_SECRET_KEY", env("MINIO_ROOT_PASSWORD", ""))
    s3_bucket = env("S3_BUCKET", "rag-documents")
    s3_secure = env("S3_SECURE", "false").lower() == "true"

    rabbit_host = env("RABBITMQ_HOST", "rabbitmq")
    rabbit_port = int(env("RABBITMQ_PORT", "5672"))
    rabbit_user = env("RABBITMQ_USER", env("RABBITMQ_DEFAULT_USER", ""))
    rabbit_password = env("RABBITMQ_PASSWORD", env("RABBITMQ_DEFAULT_PASS", ""))
    rabbit_vhost = env("RABBITMQ_VHOST", "/")
    rabbit_exchange = env("RABBITMQ_DOCUMENT_EXCHANGE", "rag.documents")

    chunk_size = int(env("INGESTION_CHUNK_SIZE", "1000"))
    chunk_overlap = int(env("INGESTION_CHUNK_OVERLAP", "100"))
    max_upload_bytes = int(env("INGESTION_MAX_UPLOAD_BYTES", str(25 * 1024 * 1024)))
    embedding_service_url = env("EMBEDDING_SERVICE_URL", "http://embedding-service:8000").rstrip("/")
    qdrant_url = env("QDRANT_URL", "http://qdrant:6333").rstrip("/")
    qdrant_collection = env("QDRANT_COLLECTION", env("INGESTION_QDRANT_COLLECTION", "rag-documents"))
    embedding_timeout = float(env("EMBEDDING_TIMEOUT_SECONDS", "60"))
    qdrant_timeout = float(env("QDRANT_TIMEOUT_SECONDS", "60"))
