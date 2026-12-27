from uuid import uuid4

import httpx


class QdrantClient:
    def __init__(self, base_url: str, collection: str, timeout: float):
        self.base_url = base_url
        self.collection = collection
        self.timeout = timeout

    async def ensure_collection(self, dimensions: int):
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.get(f"{self.base_url}/collections/{self.collection}")
            if response.status_code == 404:
                response = await client.put(
                    f"{self.base_url}/collections/{self.collection}",
                    json={"vectors": {"size": dimensions, "distance": "Cosine"}},
                )
                response.raise_for_status()
                return
            response.raise_for_status()

    async def delete_document(self, document_id: str):
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                f"{self.base_url}/collections/{self.collection}/points/delete",
                params={"wait": "true"},
                json={"filter": {"must": [{"key": "document_id", "match": {"value": document_id}}]}},
            )
            if response.status_code == 404:
                return
            response.raise_for_status()

    async def upsert(self, points: list[dict]):
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.put(
                f"{self.base_url}/collections/{self.collection}/points",
                params={"wait": "true"},
                json={"points": points},
            )
            response.raise_for_status()
