from __future__ import annotations

import asyncio
from datetime import datetime, timezone

from sqlalchemy import select

from backend.core.config import get_settings
from backend.core.logging import get_logger, setup_logging
from backend.db.models import TripWatch
from backend.db.session import get_db_session, init_db
from backend.events.kafka_bus import get_event_bus
from backend.events.schemas import EventEnvelope
from utils.currency_converter import CurrencyConverter
from utils.weather import WeatherForecastTool

logger = get_logger(__name__)

_SEVERE_KEYWORDS = ("storm", "thunder", "heavy rain", "snow", "extreme", "hurricane")


async def evaluate_watches_once() -> int:
    """Evaluate all active Weather & FX watches and emit Kafka alerts when triggered."""
    settings = get_settings()
    bus = get_event_bus()
    weather_client = WeatherForecastTool(settings.openweathermap_api_key)
    fx_client = CurrencyConverter(settings.exchange_rate_api_key)

    triggered = 0
    now = datetime.now(timezone.utc)

    with get_db_session() as db:
        watches = db.execute(
            select(TripWatch).where(TripWatch.is_active == True)  # noqa: E712
        ).scalars().all()

        for watch in watches:
            watch.last_checked_at = now
            try:
                if watch.watch_type == "weather" and watch.target_city and settings.openweathermap_api_key:
                    forecast = await asyncio.to_thread(
                        weather_client.get_forecast_weather, watch.target_city, 5
                    )
                    severe = [
                        f"{item.get('datetime')}: {item.get('weather')} ({item.get('temperature')}°C)"
                        for item in forecast
                        if any(k in str(item.get("weather", "")).lower() for k in _SEVERE_KEYWORDS)
                    ]
                    if severe:
                        await bus.publish(
                            settings.kafka_topic_alerts,
                            EventEnvelope(
                                event_type="alert.weather_warning",
                                payload={
                                    "watch_id": watch.id,
                                    "trip_id": watch.trip_id,
                                    "user_id": watch.user_id,
                                    "city": watch.target_city,
                                    "details": "; ".join(severe[:3]),
                                },
                            ),
                            key=watch.trip_id or watch.user_id,
                        )
                        watch.last_triggered_at = now
                        triggered += 1

                elif (
                    watch.watch_type == "fx"
                    and watch.from_currency
                    and watch.to_currency
                    and watch.target_rate is not None
                    and settings.exchange_rate_api_key
                ):
                    current_rate = await asyncio.to_thread(
                        fx_client.convert, 1.0, watch.from_currency, watch.to_currency
                    )
                    if current_rate >= watch.target_rate:
                        await bus.publish(
                            settings.kafka_topic_alerts,
                            EventEnvelope(
                                event_type="alert.fx_target_hit",
                                payload={
                                    "watch_id": watch.id,
                                    "trip_id": watch.trip_id,
                                    "user_id": watch.user_id,
                                    "from_currency": watch.from_currency,
                                    "to_currency": watch.to_currency,
                                    "current_rate": round(current_rate, 4),
                                    "target_rate": watch.target_rate,
                                },
                            ),
                            key=watch.trip_id or watch.user_id,
                        )
                        watch.last_triggered_at = now
                        watch.is_active = False  # One-shot target alert
                        triggered += 1
            except Exception as exc:
                logger.warning(f"Watch {watch.id} check failed: {exc}")

    return triggered


async def run_trip_watcher() -> None:
    settings = get_settings()
    setup_logging(settings.log_level)
    init_db()
    bus = get_event_bus()
    await bus.start()
    logger.info("Starting Proactive Trip Watcher...")
    while True:
        count = await evaluate_watches_once()
        if count:
            logger.info(f"Proactive Trip Watcher emitted {count} alert(s)")
        await asyncio.sleep(settings.watcher_interval_seconds)


if __name__ == "__main__":
    asyncio.run(run_trip_watcher())
