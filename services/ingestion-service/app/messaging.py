import json
from datetime import datetime, timezone
from uuid import UUID, uuid4

import aio_pika


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def event(document_id: str, job_id: str, event_type: str, payload: dict, trace_id: str | None = None) -> dict:
    return {
        "event_id": str(uuid4()),
        "document_id": str(UUID(str(document_id))),
        "job_id": str(UUID(str(job_id))),
        "event_type": event_type,
        "occurred_at": utc_now(),
        "schema_version": "1.0",
        "trace_id": str(UUID(str(trace_id))) if trace_id else None,
        "payload": payload,
    }


class RabbitMessenger:
    def __init__(self, settings):
        self.settings = settings
        self.connection = None
        self.channel = None
        self.exchange = None

    async def connect(self):
        self.connection = await aio_pika.connect_robust(
            host=self.settings.rabbit_host,
            port=self.settings.rabbit_port,
            login=self.settings.rabbit_user,
            password=self.settings.rabbit_password,
            virtualhost=self.settings.rabbit_vhost,
        )
        self.channel = await self.connection.channel(
            publisher_confirms=True,
            on_return_raises=True,
        )
        await self.channel.set_qos(prefetch_count=10)
        self.exchange = await self.channel.declare_exchange(
            self.settings.rabbit_exchange, aio_pika.ExchangeType.TOPIC, durable=True
        )
        await self.channel.declare_exchange("rag.dlx", aio_pika.ExchangeType.TOPIC, durable=True)
        dlq = await self.channel.declare_queue("rag.documents.dlq", durable=True)
        dlx = await self.channel.get_exchange("rag.dlx")
        await dlq.bind(dlx, routing_key="document.dead-letter")
        status_queue = await self.channel.declare_queue("ingestion.document.status", durable=True)
        await status_queue.bind(self.exchange, routing_key="document.ingest.processing")
        await status_queue.bind(self.exchange, routing_key="document.ingest.completed")
        await status_queue.bind(self.exchange, routing_key="document.ingest.failed")
        for name, ttl in (("rag.retry.5s", 5000), ("rag.retry.30s", 30000), ("rag.retry.300s", 300000)):
            await self.channel.declare_queue(
                name,
                durable=True,
                arguments={
                    "x-message-ttl": ttl,
                    "x-dead-letter-exchange": self.settings.rabbit_exchange,
                },
            )

    async def close(self):
        if self.connection:
            await self.connection.close()

    async def publish(self, routing_key: str, message: dict):
        if not self.exchange:
            raise RuntimeError("RabbitMQ is not connected")
        body = json.dumps(message, separators=(",", ":")).encode("utf-8")
        trace_id = message.get("trace_id")
        await self.exchange.publish(
            aio_pika.Message(
                body=body,
                content_type="application/json",
                delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
                message_id=message["event_id"],
                type=message["event_type"],
                correlation_id=trace_id,
                headers=message.get("_headers"),
            ),
            routing_key=routing_key,
        )

    async def publish_retry(self, message: dict, attempt: int):
        delay_queue = "rag.retry.5s" if attempt == 2 else ("rag.retry.30s" if attempt == 3 else "rag.retry.300s")
        retry_event = event(
            message["document_id"],
            message["job_id"],
            "document.ingest.requested",
            message["payload"],
            message.get("trace_id"),
        )
        body = json.dumps(retry_event, separators=(",", ":")).encode("utf-8")
        await self.channel.default_exchange.publish(
            aio_pika.Message(
                body=body,
                content_type="application/json",
                delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
                message_id=retry_event["event_id"],
                type="document.ingest.requested",
                correlation_id=retry_event.get("trace_id"),
                headers={"attempt": attempt},
            ),
            routing_key=delay_queue,
        )

    async def publish_dead_letter(self, message: dict):
        dlx = await self.channel.get_exchange("rag.dlx")
        body = json.dumps(message, separators=(",", ":")).encode("utf-8")
        await dlx.publish(
            aio_pika.Message(body=body, content_type="application/json", delivery_mode=aio_pika.DeliveryMode.PERSISTENT),
            routing_key="document.dead-letter",
        )
