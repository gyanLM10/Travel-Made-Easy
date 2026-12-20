from __future__ import annotations

import asyncio
from datetime import datetime, timezone

from backend.agent.llm_router import get_llm_router
from backend.cache.redis_cache import get_cache
from backend.core.config import get_settings
from backend.core.logging import correlation_id_ctx, get_logger, setup_logging
from backend.db.models import Trip
from backend.db.session import get_db_session, init_db
from backend.events.kafka_bus import get_event_bus
from backend.events.schemas import EventEnvelope

logger = get_logger(__name__)


async def handle_trip_request(event: EventEnvelope) -> None:
    """Process a single `trip.requests` event: cache lookup -> LangGraph -> DB -> Kafka."""
    settings = get_settings()
    cache = get_cache()
    bus = get_event_bus()
    router = get_llm_router()

    trip_id = event.payload["trip_id"]
    user_id = event.payload.get("user_id", "anonymous")
    question = event.payload["query"]
    force_refresh = bool(event.payload.get("force_refresh", False))
    correlation_id_ctx.set(event.correlation_id)

    sse_channel = f"trip:progress:{trip_id}"

    async def _emit_progress(stage: str, message: str, extra: dict | None = None) -> None:
        payload = {"trip_id": trip_id, "user_id": user_id, "stage": stage, "message": message}
        if extra:
            payload.update(extra)
        await cache.publish(sse_channel, payload)

    with get_db_session() as db:
        trip = db.get(Trip, trip_id)
        if trip is None:
            logger.warning(f"Trip {trip_id} not found; skipping")
            return
        trip.status = "PROCESSING"

    await _emit_progress("started", "Trip planning started...")
    await bus.publish(
        settings.kafka_topic_trip_events,
        EventEnvelope(
            event_type="trip.started",
            correlation_id=event.correlation_id,
            payload={"trip_id": trip_id, "user_id": user_id, "query": question},
        ),
        key=trip_id,
    )

    loop = asyncio.get_running_loop()

    def _sync_progress(stage: str, msg: str) -> None:
        asyncio.run_coroutine_threadsafe(_emit_progress(stage, msg), loop)

    cache_key = cache.canonical_key("plan", question)
    try:
        result, cache_hit = await cache.get_or_compute(
            key=cache_key,
            ttl_seconds=settings.cache_ttl_plan,
            compute_fn=lambda: router.run_plan(question, progress_cb=_sync_progress),
            force_refresh=force_refresh,
        )

        plan_text = result["plan"]
        validation = result.get("validation", {})
        score = validation.get("confidence_score", -1)
        provider_used = result.get("provider_used", "cache" if cache_hit else "openai")
        latency_ms = float(result.get("latency_ms", 0.0))

        with get_db_session() as db:
            trip = db.get(Trip, trip_id)
            if trip is not None:
                trip.status = "COMPLETED"
                trip.markdown_plan = plan_text
                trip.validation_report = validation
                trip.confidence_score = score
                trip.provider_used = provider_used
                trip.cache_hit = cache_hit
                trip.latency_ms = latency_ms
                trip.completed_at = datetime.now(timezone.utc)

        await _emit_progress(
            "completed",
            "Your travel plan is ready!",
            extra={"confidence_score": score, "cache_hit": cache_hit},
        )

        # Publish completion event for Notification Service
        await bus.publish(
            settings.kafka_topic_trip_events,
            EventEnvelope(
                event_type="trip.completed",
                correlation_id=event.correlation_id,
                payload={
                    "trip_id": trip_id,
                    "user_id": user_id,
                    "query": question,
                    "confidence_score": score,
                    "cache_hit": cache_hit,
                    "summary": validation.get("summary", ""),
                },
            ),
            key=trip_id,
        )

        # Publish usage analytics event
        token_usage = result.get("token_usage") or {}
        await bus.publish(
            settings.kafka_topic_analytics,
            EventEnvelope(
                event_type="analytics.plan_completed",
                correlation_id=event.correlation_id,
                payload={
                    "trip_id": trip_id,
                    "provider": provider_used,
                    "model_name": settings.openai_model if provider_used == "openai" else settings.groq_model,
                    "cache_hit": cache_hit,
                    "latency_ms": latency_ms,
                    "confidence_score": score,
                    "input_tokens": 0 if cache_hit else token_usage.get("input_tokens"),
                    "output_tokens": 0 if cache_hit else token_usage.get("output_tokens"),
                    "total_tokens": 0 if cache_hit else token_usage.get("total_tokens"),
                    "estimated_cost_usd": 0.0 if cache_hit else token_usage.get("estimated_cost_usd"),
                    "usage_source": "cache" if cache_hit else token_usage.get("usage_source"),
                },
            ),
            key=trip_id,
        )

    except Exception as exc:
        logger.error(f"Trip {trip_id} failed: {exc}")
        with get_db_session() as db:
            trip = db.get(Trip, trip_id)
            if trip is not None:
                trip.status = "FAILED"
                trip.error_message = str(exc)

        await _emit_progress("failed", f"Trip planning failed: {exc}")
        await bus.publish(
            settings.kafka_topic_trip_events,
            EventEnvelope(
                event_type="trip.failed",
                correlation_id=event.correlation_id,
                payload={"trip_id": trip_id, "user_id": user_id, "error": str(exc)},
            ),
            key=trip_id,
        )
        raise


async def run_planner_worker() -> None:
    settings = get_settings()
    setup_logging(settings.log_level)
    init_db()
    bus = get_event_bus()
    await bus.start()
    logger.info("Starting Planner Worker...")
    await bus.consume(
        topics=[settings.kafka_topic_trip_requests],
        group_id="planner-workers",
        handler=handle_trip_request,
        dlq_topic=settings.kafka_topic_trip_dlq,
    )


if __name__ == "__main__":
    asyncio.run(run_planner_worker())
