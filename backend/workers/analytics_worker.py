from __future__ import annotations

import asyncio

from backend.core.config import get_settings
from backend.core.logging import get_logger, setup_logging
from backend.db.models import UsageAnalytics
from backend.db.session import get_db_session, init_db
from backend.events.kafka_bus import get_event_bus
from backend.events.schemas import EventEnvelope

logger = get_logger(__name__)


async def handle_analytics_event(event: EventEnvelope) -> None:
    p = event.payload
    with get_db_session() as db:
        db.add(
            UsageAnalytics(
                trip_id=p.get("trip_id"),
                event_type=event.event_type,
                provider=p.get("provider"),
                model_name=p.get("model_name"),
                cache_hit=bool(p.get("cache_hit", False)),
                latency_ms=p.get("latency_ms"),
                confidence_score=p.get("confidence_score"),
            )
        )


async def run_analytics_worker() -> None:
    settings = get_settings()
    setup_logging(settings.log_level)
    init_db()
    bus = get_event_bus()
    await bus.start()
    logger.info("Starting Analytics Worker...")
    await bus.consume(
        topics=[settings.kafka_topic_analytics],
        group_id="analytics-svc",
        handler=handle_analytics_event,
    )


if __name__ == "__main__":
    asyncio.run(run_analytics_worker())
