# Shared Schemas

Keep shared schemas small, explicit, and versioned.

Document schemas and RabbitMQ event schemas should live here as Pydantic models or JSON Schema.
Consumers must validate the `schema_version` field and tolerate unknown fields where practical.

The initial Pydantic contract is `v1.py`; import models from this package.
Schema version: `1.0`. Requires Pydantic 2.x.

## Ingestion contracts

- `document-ingest.v1.json` — envelope for document ingestion lifecycle events.
- Event routing keys and HTTP endpoints are documented in `DESIGN.md`.
