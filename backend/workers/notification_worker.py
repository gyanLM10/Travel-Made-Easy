from __future__ import annotations

import asyncio

from sqlalchemy import select

from backend.cache.redis_cache import get_cache
from backend.core.config import get_settings
from backend.core.logging import correlation_id_ctx, get_logger, setup_logging
from backend.db.models import NotificationLog, NotificationPreference
from backend.db.session import get_db_session, init_db
from backend.events.kafka_bus import get_event_bus
from backend.events.schemas import EventEnvelope
from backend.services.notifier import NotificationDispatcher

logger = get_logger(__name__)
_dispatcher = NotificationDispatcher()


def _format_notification(event: EventEnvelope) -> tuple[str, str]:
    etype = event.event_type
    p = event.payload
    if etype == "trip.completed":
        score = p.get("confidence_score", "N/A")
        return (
            f"Your AI Travel Plan is Ready (Confidence: {score}/100)",
            f"Your itinerary for '{p.get('query', '')}' is complete.\n"
            f"Trip ID: {p.get('trip_id')}\n"
            f"Critic Summary: {p.get('summary', 'Verified')}",
        )
    if etype == "trip.failed":
        return (
            "Travel Plan Generation Failed",
            f"We couldn't complete trip {p.get('trip_id')}. Reason: {p.get('error')}",
        )
    if etype == "alert.weather_warning":
        return (
            f"Weather Alert for {p.get('city', 'your destination')}",
            f"Forecast update for trip {p.get('trip_id')}: {p.get('details', '')}",
        )
    if etype == "alert.fx_target_hit":
        return (
            f"FX Target Reached: {p.get('from_currency')} -> {p.get('to_currency')}",
            f"Current rate ({p.get('current_rate')}) met your target ({p.get('target_rate')}).",
        )
    return (f"Travel-Made-Easy Update: {etype}", str(p))


async def handle_notification_event(event: EventEnvelope) -> None:
    """
    Idempotent multi-channel notification consumer.
    Handles `trip.events` and `alerts.monitoring`.
    """
    if event.event_type == "trip.started":
        return  # Progress is already pushed via SSE

    correlation_id_ctx.set(event.correlation_id)
    cache = get_cache()

    # Idempotency guard: prevent duplicate notifications on Kafka redelivery
    claimed = await cache.claim_idempotency_key(f"notif:{event.event_id}")
    if not claimed:
        logger.info(f"Duplicate notification event {event.event_id} skipped")
        return

    user_id = event.payload.get("user_id", "anonymous")
    trip_id = event.payload.get("trip_id")
    subject, body = _format_notification(event)

    with get_db_session() as db:
        pref = db.execute(
            select(NotificationPreference).where(NotificationPreference.user_id == user_id)
        ).scalar_one_or_none()

        # Always push in-app notification via Redis Pub/Sub if enabled (or default)
        if pref is None or pref.enable_in_app:
            await cache.publish(
                f"user:notifications:{user_id}",
                {
                    "event_id": event.event_id,
                    "event_type": event.event_type,
                    "trip_id": trip_id,
                    "subject": subject,
                    "body": body,
                },
            )
            db.add(
                NotificationLog(
                    event_id=event.event_id,
                    trip_id=trip_id,
                    user_id=user_id,
                    channel="in_app",
                    recipient=user_id,
                    subject=subject,
                    status="SENT",
                )
            )

        if pref and pref.enable_email and pref.email:
            try:
                await _dispatcher.send_email(pref.email, subject, body)
                db.add(
                    NotificationLog(
                        event_id=event.event_id,
                        trip_id=trip_id,
                        user_id=user_id,
                        channel="email",
                        recipient=pref.email,
                        subject=subject,
                        status="SENT",
                    )
                )
            except Exception as exc:
                db.add(
                    NotificationLog(
                        event_id=event.event_id,
                        trip_id=trip_id,
                        user_id=user_id,
                        channel="email",
                        recipient=pref.email,
                        subject=subject,
                        status="FAILED",
                        error_message=str(exc),
                    )
                )
                raise

        if pref and pref.enable_webhook and pref.webhook_url:
            try:
                await _dispatcher.send_webhook(
                    pref.webhook_url,
                    {
                        "event_id": event.event_id,
                        "event_type": event.event_type,
                        "trip_id": trip_id,
                        "subject": subject,
                        "body": body,
                    },
                    secret=pref.webhook_secret,
                )
                db.add(
                    NotificationLog(
                        event_id=event.event_id,
                        trip_id=trip_id,
                        user_id=user_id,
                        channel="webhook",
                        recipient=pref.webhook_url,
                        subject=subject,
                        status="SENT",
                    )
                )
            except Exception as exc:
                db.add(
                    NotificationLog(
                        event_id=event.event_id,
                        trip_id=trip_id,
                        user_id=user_id,
                        channel="webhook",
                        recipient=pref.webhook_url,
                        subject=subject,
                        status="FAILED",
                        error_message=str(exc),
                    )
                )
                raise


async def run_notification_worker() -> None:
    settings = get_settings()
    setup_logging(settings.log_level)
    init_db()
    bus = get_event_bus()
    await bus.start()
    logger.info("Starting Notification Worker...")
    await bus.consume(
        topics=[settings.kafka_topic_trip_events, settings.kafka_topic_alerts],
        group_id="notification-svc",
        handler=handle_notification_event,
        dlq_topic=settings.kafka_topic_notifications_dlq,
    )


if __name__ == "__main__":
    asyncio.run(run_notification_worker())
