from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from typing import Awaitable, Callable

from backend.core.config import get_settings
from backend.core.logging import get_logger
from backend.core.metrics import metrics
from backend.events.schemas import EventEnvelope

logger = get_logger(__name__)

EventHandler = Callable[[EventEnvelope], Awaitable[None]]


class EventBus:
    """
    Kafka-first async event bus (aiokafka) with an in-process asyncio fallback
    so local dev & pytest work seamlessly without Docker, while Docker Compose
    runs full Redpanda/Kafka with consumer groups and Dead-Letter Queues (DLQ).
    """

    def __init__(self, bootstrap_servers: str = "") -> None:
        self._bootstrap_servers = bootstrap_servers
        self._producer = None
        self._started = False
        # In-memory topic -> consumer_group -> queue
        self._mem_queues: dict[str, dict[str, asyncio.Queue[EventEnvelope]]] = defaultdict(dict)
        self._dlq_records: list[tuple[str, EventEnvelope, str]] = []

    @property
    def is_kafka_enabled(self) -> bool:
        return bool(self._bootstrap_servers)

    async def start(self) -> None:
        if self._started:
            return
        if self._bootstrap_servers:
            try:
                from aiokafka import AIOKafkaProducer  # type: ignore

                self._producer = AIOKafkaProducer(
                    bootstrap_servers=self._bootstrap_servers,
                    value_serializer=lambda v: json.dumps(v, default=str).encode("utf-8"),
                    key_serializer=lambda k: k.encode("utf-8") if k else None,
                    acks="all",
                )
                await self._producer.start()
                logger.info(f"Connected Kafka producer to {self._bootstrap_servers}")
            except Exception as exc:
                logger.warning(f"Kafka unavailable ({exc}); using in-memory async event bus")
                self._producer = None
        self._started = True

    async def stop(self) -> None:
        if self._producer is not None:
            await self._producer.stop()
            self._producer = None
        self._started = False

    async def publish(
        self, topic: str, event: EventEnvelope, key: str | None = None
    ) -> None:
        if not self._started:
            await self.start()

        metrics.inc("tme_events_published_total", topic=topic, event_type=event.event_type)

        if self._producer is not None:
            await self._producer.send_and_wait(topic, value=event.model_dump(), key=key)
            return

        # In-memory fan-out to all registered consumer groups on this topic
        groups = self._mem_queues.get(topic, {})
        for queue in groups.values():
            await queue.put(event)

    async def consume(
        self,
        topics: list[str],
        group_id: str,
        handler: EventHandler,
        dlq_topic: str | None = None,
        max_retries: int = 3,
    ) -> None:
        """Continuously consume events from Kafka (or in-memory bus) with retry + DLQ."""
        if self._bootstrap_servers:
            try:
                from aiokafka import AIOKafkaConsumer  # type: ignore

                consumer = AIOKafkaConsumer(
                    *topics,
                    bootstrap_servers=self._bootstrap_servers,
                    group_id=group_id,
                    value_deserializer=lambda v: json.loads(v.decode("utf-8")),
                    enable_auto_commit=False,
                    auto_offset_reset="earliest",
                )
                await consumer.start()
                logger.info(f"Kafka consumer '{group_id}' subscribed to {topics}")
                try:
                    async for msg in consumer:
                        event = EventEnvelope.model_validate(msg.value)
                        await self._handle_with_dlq(event, handler, dlq_topic, max_retries)
                        await consumer.commit()
                finally:
                    await consumer.stop()
                return
            except Exception as exc:
                logger.warning(f"Kafka consumer '{group_id}' fallback to in-memory ({exc})")

        # In-memory consumer loop
        queues: list[asyncio.Queue[EventEnvelope]] = []
        for topic in topics:
            q = self._mem_queues[topic].setdefault(group_id, asyncio.Queue())
            queues.append(q)

        async def _drain(q: asyncio.Queue[EventEnvelope]) -> None:
            while True:
                event = await q.get()
                try:
                    await self._handle_with_dlq(event, handler, dlq_topic, max_retries)
                finally:
                    q.task_done()

        await asyncio.gather(*(_drain(q) for q in queues))

    async def _handle_with_dlq(
        self,
        event: EventEnvelope,
        handler: EventHandler,
        dlq_topic: str | None,
        max_retries: int,
    ) -> None:
        last_exc: Exception | None = None
        for attempt in range(1, max_retries + 1):
            try:
                await handler(event)
                metrics.inc("tme_events_consumed_total", event_type=event.event_type, status="ok")
                return
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    f"Handler failed for event {event.event_id} (attempt {attempt}/{max_retries}): {exc}"
                )
                if attempt < max_retries:
                    await asyncio.sleep(min(2.0 ** (attempt - 1), 5.0))

        metrics.inc("tme_events_consumed_total", event_type=event.event_type, status="dlq")
        if dlq_topic:
            dlq_event = EventEnvelope(
                event_id=event.event_id,
                event_type=f"{event.event_type}.dlq",
                correlation_id=event.correlation_id,
                retry_count=max_retries,
                payload={
                    "original_event": event.model_dump(),
                    "error": str(last_exc),
                },
            )
            self._dlq_records.append((dlq_topic, dlq_event, str(last_exc)))
            await self.publish(dlq_topic, dlq_event, key=event.event_id)


_bus_instance: EventBus | None = None


def get_event_bus() -> EventBus:
    global _bus_instance
    if _bus_instance is None:
        _bus_instance = EventBus(get_settings().kafka_bootstrap_servers)
    return _bus_instance


def reset_event_bus() -> None:
    global _bus_instance
    _bus_instance = None
