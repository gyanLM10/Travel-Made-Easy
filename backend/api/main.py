from __future__ import annotations

import asyncio
import json
import time
import uuid
from contextlib import asynccontextmanager
from datetime import date, datetime, timezone
from typing import AsyncIterator

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, StreamingResponse
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from backend.api.schemas import (
    CreateTripRequest,
    CreateWatchRequest,
    NotificationLogResponse,
    NotificationPreferenceRequest,
    NotificationPreferenceResponse,
    RefineTripRequest,
    TripResponse,
    WatchResponse,
)
from backend.cache.redis_cache import get_cache
from backend.core.config import get_settings
from backend.core.logging import correlation_id_ctx, get_logger, setup_logging
from backend.core.metrics import metrics
from backend.core.resilience import sanitize_travel_query
from backend.db.models import NotificationLog, NotificationPreference, Trip, TripWatch
from backend.db.session import get_db, get_db_session, init_db
from backend.events.kafka_bus import get_event_bus
from backend.events.schemas import EventEnvelope
from backend.services.exporters import generate_ics_calendar
from backend.workers.analytics_worker import handle_analytics_event
from backend.workers.notification_worker import handle_notification_event
from backend.workers.planner_worker import handle_trip_request

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    setup_logging(settings.log_level)
    init_db()
    bus = get_event_bus()
    await bus.start()

    # In local single-node mode (no external Kafka broker), run consumers in-process
    bg_tasks: list[asyncio.Task] = []
    if not bus.is_kafka_enabled:
        logger.info("Running local in-process event consumers (set KAFKA_BOOTSTRAP_SERVERS for distributed mode)")
        bg_tasks.append(
            asyncio.create_task(
                bus.consume(
                    [settings.kafka_topic_trip_requests],
                    "planner-workers",
                    handle_trip_request,
                    dlq_topic=settings.kafka_topic_trip_dlq,
                )
            )
        )
        bg_tasks.append(
            asyncio.create_task(
                bus.consume(
                    [settings.kafka_topic_trip_events, settings.kafka_topic_alerts],
                    "notification-svc",
                    handle_notification_event,
                    dlq_topic=settings.kafka_topic_notifications_dlq,
                )
            )
        )
        bg_tasks.append(
            asyncio.create_task(
                bus.consume(
                    [settings.kafka_topic_analytics],
                    "analytics-svc",
                    handle_analytics_event,
                )
            )
        )

    yield

    for task in bg_tasks:
        task.cancel()
    await bus.stop()
    await get_cache().close()


app = FastAPI(
    title="Travel-Made-Easy API",
    version="2.0.0",
    description="Event-driven, scalable AI Travel Planning Platform powered by FastAPI, LangGraph, Kafka, Redis, and PostgreSQL.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def observability_middleware(request: Request, call_next):
    corr_id = request.headers.get("X-Correlation-ID", str(uuid.uuid4()))
    token = correlation_id_ctx.set(corr_id)
    started = time.perf_counter()
    try:
        response: Response = await call_next(request)
        elapsed = time.perf_counter() - started
        metrics.inc(
            "tme_http_requests_total",
            method=request.method,
            path=request.url.path,
            status=str(response.status_code),
        )
        metrics.observe(
            "tme_http_request_duration_seconds",
            elapsed,
            method=request.method,
            path=request.url.path,
        )
        response.headers["X-Correlation-ID"] = corr_id
        return response
    finally:
        correlation_id_ctx.reset(token)


# ── Health & Metrics ──────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "service": "travel-made-easy-api"}


@app.get("/ready")
async def readiness():
    settings = get_settings()
    return {
        "status": "ready",
        "kafka_mode": "distributed" if settings.kafka_bootstrap_servers else "in_memory",
        "cache_mode": "redis" if settings.redis_url else "in_memory",
        "database": "postgres" if settings.database_url.startswith("postgres") else "sqlite",
    }


@app.get("/metrics", response_class=PlainTextResponse)
async def prometheus_metrics():
    return PlainTextResponse(metrics.render_prometheus(), media_type="text/plain; version=0.0.4")


# ── Trips API (Async Kafka Producer + SSE Streaming) ──────────────────────────

@app.post("/api/v1/trips", response_model=TripResponse, status_code=status.HTTP_202_ACCEPTED)
async def create_trip(
    payload: CreateTripRequest,
    request: Request,
    db: Session = Depends(get_db),
):
    settings = get_settings()
    cache = get_cache()

    # Sliding-window rate limit per IP
    client_ip = request.client.host if request.client else "unknown"
    allowed, remaining, retry_after = await cache.check_rate_limit(
        f"ip:{client_ip}", limit=settings.rate_limit_requests_per_minute, window_seconds=60
    )
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Please try again shortly.",
            headers={"Retry-After": str(retry_after)},
        )

    try:
        cleaned_query = sanitize_travel_query(payload.query, max_length=settings.max_query_length)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    # Edge cache short-circuit: serve warm Redis hits immediately to avoid
    # head-of-line blocking behind long-running cold LLM jobs in the worker queue.
    if not payload.force_refresh:
        t_cache = time.perf_counter()
        cached = await cache.get_json(cache.canonical_key("plan", cleaned_query))
        if cached is not None:
            validation = cached.get("validation") or {}
            score = validation.get("confidence_score", -1)
            trip = Trip(
                user_id=payload.user_id,
                query=cleaned_query,
                destination=payload.destination,
                days=payload.days,
                status="COMPLETED",
                markdown_plan=cached.get("plan"),
                validation_report=validation,
                confidence_score=score,
                provider_used="cache",
                cache_hit=True,
                latency_ms=round((time.perf_counter() - t_cache) * 1000.0, 2),
                completed_at=datetime.now(timezone.utc),
            )
            db.add(trip)
            db.commit()
            db.refresh(trip)

            bus = get_event_bus()
            await bus.publish(
                settings.kafka_topic_trip_events,
                EventEnvelope(
                    event_type="trip.completed",
                    correlation_id=correlation_id_ctx.get(),
                    payload={
                        "trip_id": trip.id,
                        "user_id": trip.user_id,
                        "query": trip.query,
                        "confidence_score": score,
                        "cache_hit": True,
                        "summary": validation.get("summary", ""),
                    },
                ),
                key=trip.id,
            )
            return trip

    trip = Trip(
        user_id=payload.user_id,
        query=cleaned_query,
        destination=payload.destination,
        days=payload.days,
        status="PENDING",
    )
    db.add(trip)
    db.commit()
    db.refresh(trip)

    bus = get_event_bus()
    await bus.publish(
        settings.kafka_topic_trip_requests,
        EventEnvelope(
            event_type="trip.requested",
            correlation_id=correlation_id_ctx.get(),
            payload={
                "trip_id": trip.id,
                "user_id": trip.user_id,
                "query": trip.query,
                "force_refresh": payload.force_refresh,
            },
        ),
        key=trip.user_id,
    )
    return trip


@app.post("/api/v1/trips/{trip_id}/refine", response_model=TripResponse, status_code=status.HTTP_202_ACCEPTED)
async def refine_trip(
    trip_id: str,
    payload: RefineTripRequest,
    db: Session = Depends(get_db),
):
    """Create a follow-up trip refining an existing itinerary with user feedback."""
    settings = get_settings()
    parent = db.get(Trip, trip_id)
    if parent is None:
        raise HTTPException(status_code=404, detail="Parent trip not found.")
    if not parent.markdown_plan:
        raise HTTPException(status_code=400, detail="Parent trip has not completed yet.")

    refined_query = (
        f"Original request: {parent.query}\n\n"
        f"Previous itinerary summary:\n{parent.markdown_plan[:1200]}\n\n"
        f"User refinement request: {payload.feedback}\n"
        f"Please update the complete travel plan accordingly."
    )
    child = Trip(
        user_id=payload.user_id,
        query=refined_query,
        destination=parent.destination,
        days=parent.days,
        status="PENDING",
    )
    db.add(child)
    db.commit()
    db.refresh(child)

    await get_event_bus().publish(
        settings.kafka_topic_trip_requests,
        EventEnvelope(
            event_type="trip.requested",
            correlation_id=correlation_id_ctx.get(),
            payload={
                "trip_id": child.id,
                "user_id": child.user_id,
                "query": child.query,
                "force_refresh": True,
            },
        ),
        key=child.user_id,
    )
    return child


@app.get("/api/v1/trips", response_model=list[TripResponse])
async def list_trips(
    user_id: str = Query(default="anonymous"),
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
):
    rows = db.execute(
        select(Trip)
        .where(Trip.user_id == user_id)
        .order_by(desc(Trip.created_at))
        .limit(limit)
    ).scalars().all()
    return rows


@app.get("/api/v1/trips/{trip_id}", response_model=TripResponse)
async def get_trip(trip_id: str, db: Session = Depends(get_db)):
    trip = db.get(Trip, trip_id)
    if trip is None:
        raise HTTPException(status_code=404, detail="Trip not found.")
    return trip


@app.get("/api/v1/share/{share_slug}", response_model=TripResponse)
async def get_shared_trip(share_slug: str, db: Session = Depends(get_db)):
    trip = db.execute(select(Trip).where(Trip.share_slug == share_slug)).scalar_one_or_none()
    if trip is None:
        raise HTTPException(status_code=404, detail="Shared trip not found.")
    return trip


@app.get("/api/v1/trips/{trip_id}/stream")
async def stream_trip_progress(trip_id: str, db: Session = Depends(get_db)):
    """Real-time Server-Sent Events (SSE) progress stream for a trip job."""
    trip = db.get(Trip, trip_id)
    if trip is None:
        raise HTTPException(status_code=404, detail="Trip not found.")

    cache = get_cache()

    async def event_generator() -> AsyncIterator[str]:
        # If already terminal, emit immediately and close
        if trip.status in ("COMPLETED", "FAILED"):
            terminal = {
                "trip_id": trip.id,
                "stage": trip.status.lower(),
                "message": "Trip already finished.",
                "confidence_score": trip.confidence_score,
            }
            yield f"data: {json.dumps(terminal)}\n\n"
            return

        channel = f"trip:progress:{trip_id}"
        sub_iter = cache.subscribe(channel).__aiter__()
        try:
            while True:
                try:
                    msg = await asyncio.wait_for(sub_iter.__anext__(), timeout=2.0)
                    yield f"data: {json.dumps(msg)}\n\n"
                    if msg.get("stage") in ("completed", "failed"):
                        break
                except asyncio.TimeoutError:
                    # Fallback DB check prevents missed Pub/Sub race on fast cache hits
                    with get_db_session() as poll_db:
                        latest = poll_db.get(Trip, trip_id)
                        if latest and latest.status in ("COMPLETED", "FAILED"):
                            terminal = {
                                "trip_id": latest.id,
                                "stage": latest.status.lower(),
                                "message": "Your travel plan is ready!" if latest.status == "COMPLETED" else (latest.error_message or "Failed"),
                                "confidence_score": latest.confidence_score,
                            }
                            yield f"data: {json.dumps(terminal)}\n\n"
                            break
        finally:
            await sub_iter.aclose()

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/api/v1/trips/{trip_id}/export/ics")
async def export_trip_ics(
    trip_id: str,
    start_date: date | None = Query(default=None),
    db: Session = Depends(get_db),
):
    """Export a completed trip itinerary as an iCalendar (.ics) file."""
    trip = db.get(Trip, trip_id)
    if trip is None:
        raise HTTPException(status_code=404, detail="Trip not found.")
    if not trip.markdown_plan:
        raise HTTPException(status_code=400, detail="Trip itinerary is not ready for export.")

    title = trip.destination or f"Travel Plan ({trip.id[:8]})"
    ics_content = generate_ics_calendar(
        trip_id=trip.id,
        title=title,
        markdown_plan=trip.markdown_plan,
        start_date=start_date,
    )
    return Response(
        content=ics_content,
        media_type="text/calendar; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="trip-{trip.id[:8]}.ics"'},
    )


# ── Notification Preferences & Logs ───────────────────────────────────────────

@app.put("/api/v1/notifications/preferences", response_model=NotificationPreferenceResponse)
async def upsert_notification_preferences(
    payload: NotificationPreferenceRequest,
    db: Session = Depends(get_db),
):
    pref = db.execute(
        select(NotificationPreference).where(NotificationPreference.user_id == payload.user_id)
    ).scalar_one_or_none()

    if pref is None:
        pref = NotificationPreference(**payload.model_dump())
        db.add(pref)
    else:
        for field, val in payload.model_dump().items():
            setattr(pref, field, val)

    db.commit()
    db.refresh(pref)
    return pref


@app.get("/api/v1/notifications/preferences/{user_id}", response_model=NotificationPreferenceResponse)
async def get_notification_preferences(user_id: str, db: Session = Depends(get_db)):
    pref = db.execute(
        select(NotificationPreference).where(NotificationPreference.user_id == user_id)
    ).scalar_one_or_none()
    if pref is None:
        raise HTTPException(status_code=404, detail="Notification preferences not configured.")
    return pref


@app.get("/api/v1/notifications/{user_id}", response_model=list[NotificationLogResponse])
async def list_notification_logs(
    user_id: str,
    limit: int = Query(default=30, ge=1, le=100),
    db: Session = Depends(get_db),
):
    return db.execute(
        select(NotificationLog)
        .where(NotificationLog.user_id == user_id)
        .order_by(desc(NotificationLog.created_at))
        .limit(limit)
    ).scalars().all()


# ── Proactive Trip Watches (Weather & FX Alerts) ──────────────────────────────

@app.post("/api/v1/watches", response_model=WatchResponse, status_code=status.HTTP_201_CREATED)
async def create_watch(payload: CreateWatchRequest, db: Session = Depends(get_db)):
    if payload.watch_type == "weather" and not payload.target_city:
        raise HTTPException(status_code=400, detail="target_city is required for weather watches.")
    if payload.watch_type == "fx" and not (
        payload.from_currency and payload.to_currency and payload.target_rate
    ):
        raise HTTPException(
            status_code=400,
            detail="from_currency, to_currency, and target_rate are required for FX watches.",
        )

    watch = TripWatch(**payload.model_dump())
    db.add(watch)
    db.commit()
    db.refresh(watch)
    return watch


@app.get("/api/v1/watches/{user_id}", response_model=list[WatchResponse])
async def list_watches(user_id: str, db: Session = Depends(get_db)):
    return db.execute(
        select(TripWatch)
        .where(TripWatch.user_id == user_id)
        .order_by(desc(TripWatch.created_at))
    ).scalars().all()


@app.delete("/api/v1/watches/{watch_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_watch(watch_id: str, db: Session = Depends(get_db)):
    watch = db.get(TripWatch, watch_id)
    if watch is None:
        raise HTTPException(status_code=404, detail="Watch not found.")
    db.delete(watch)
    db.commit()


# ── Voice Transcription ───────────────────────────────────────────────────────

@app.post("/api/v1/transcribe")
async def transcribe_audio_endpoint(file: UploadFile = File(...)):
    try:
        from utils.speech_to_text import transcribe_audio

        text = await asyncio.to_thread(transcribe_audio, file.file)
        return {"text": text}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Transcription unavailable: {exc}") from exc
