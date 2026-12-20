from __future__ import annotations

import asyncio
import hmac
import json
import time
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from backend.cache.redis_cache import CacheService, get_cache, reset_cache
from backend.core.config import get_settings
from backend.core.resilience import CircuitBreaker, CircuitBreakerOpenError
from backend.db.models import NotificationLog, NotificationPreference, Trip
from backend.db.session import get_db_session, init_db, reset_engine
from backend.events.kafka_bus import EventBus, reset_event_bus
from backend.events.schemas import EventEnvelope
from backend.services.notifier import sign_webhook_payload
from backend.workers.notification_worker import handle_notification_event


def _verify_webhook_signature(payload: bytes, header_sig: str, secret: str) -> bool:
    expected = sign_webhook_payload(payload, secret)
    return hmac.compare_digest(expected, header_sig)


def test_1_circuit_breaker_external_api_unavailable_and_recovery():
    """Simulate unavailable external API: CLOSED -> OPEN (fail-fast) -> HALF_OPEN -> CLOSED."""
    cb = CircuitBreaker("ext_places_api", failure_threshold=3, recovery_timeout_seconds=0.08)
    downstream_calls = 0

    def _flaky_api(should_fail: bool = True) -> str:
        nonlocal downstream_calls
        downstream_calls += 1
        if should_fail:
            raise ConnectionError("503 Service Unavailable")
        return "200 OK"

    # 3 consecutive failures open the breaker
    for _ in range(3):
        with pytest.raises(ConnectionError):
            cb.call(_flaky_api, True)
    assert cb.state == "OPEN"
    assert downstream_calls == 3

    # 4th call fails fast without touching downstream API
    t0 = time.perf_counter()
    with pytest.raises(CircuitBreakerOpenError):
        cb.call(_flaky_api, True)
    fail_fast_ms = (time.perf_counter() - t0) * 1000.0
    assert downstream_calls == 3  # zero extra downstream traffic
    assert fail_fast_ms < 2.0

    # After recovery timeout -> HALF_OPEN -> single probe succeeds -> CLOSED
    time.sleep(0.10)
    assert cb.state == "HALF_OPEN"
    assert cb.call(_flaky_api, False) == "200 OK"
    assert cb.state == "CLOSED"


def test_2_rate_limiter_enforces_exact_quota_and_retry_after(tmp_path):
    """Send 15 requests against limit=5/min: exact 5 accepted (202), 10 rejected (429 + Retry-After)."""
    settings = get_settings()
    orig_limit = settings.rate_limit_requests_per_minute
    settings.rate_limit_requests_per_minute = 5
    reset_engine(f"sqlite:///{tmp_path / 'rl.db'}")
    init_db()
    reset_cache()
    reset_event_bus()

    from backend.api.main import app

    fake = {
        "plan": "### Day 1: Rome\nOff-beat hotel restaurant attraction metro weather 20C cost $200.",
        "validation": {"confidence_score": 85, "trustworthy": True, "uncertain_claims": [], "verified_by_tools": [], "summary": "ok"},
        "provider_used": "openai",
        "latency_ms": 5.0,
    }
    try:
        with patch("backend.agent.llm_router.LLMRouter.run_plan", new=AsyncMock(return_value=fake)):
            with TestClient(app) as client:
                accepted = 0
                rejected = 0
                retry_headers = []
                for i in range(15):
                    r = client.post("/api/v1/trips", json={"query": f"Trip to Rome #{i}", "user_id": "rl-u"})
                    if r.status_code == 202:
                        accepted += 1
                    elif r.status_code == 429:
                        rejected += 1
                        retry_headers.append(int(r.headers.get("Retry-After", "0")))
                assert accepted == 5
                assert rejected == 10
                assert all(h > 0 for h in retry_headers)
    finally:
        settings.rate_limit_requests_per_minute = orig_limit


def test_3_dead_letter_queue_retries_and_routes_poison_pill():
    """Events repeatedly failing processing retry max_retries=3 times then land on DLQ with metadata."""
    attempts = 0

    async def _run():
        nonlocal attempts
        bus = EventBus("")
        await bus.start()

        async def _poison_handler(_ev: EventEnvelope) -> None:
            nonlocal attempts
            attempts += 1
            raise RuntimeError("Downstream SMTP connection refused")

        poison = EventEnvelope(
            event_id="evt-poison-001",
            event_type="trip.completed",
            correlation_id="corr-dlq-test",
            payload={"trip_id": "trip-999", "user_id": "u1"},
        )
        # Speed up exponential backoff sleep during test
        with patch("asyncio.sleep", new=AsyncMock()):
            await bus._handle_with_dlq(poison, _poison_handler, dlq_topic="notifications.dlq", max_retries=3)

        assert attempts == 3
        assert len(bus._dlq_records) == 1
        topic, dlq_ev, err = bus._dlq_records[0]
        assert topic == "notifications.dlq"
        assert dlq_ev.event_type == "trip.completed.dlq"
        assert dlq_ev.retry_count == 3
        assert dlq_ev.payload["original_event"]["event_id"] == "evt-poison-001"
        assert "SMTP connection refused" in err

    asyncio.run(_run())


def test_4_idempotency_prevents_duplicate_notifications(tmp_path):
    """Submitting the exact same notification event 5 times dispatches and logs ONLY 1 notification."""
    reset_engine(f"sqlite:///{tmp_path / 'idem.db'}")
    init_db()
    reset_cache()

    email_mock = AsyncMock()
    with get_db_session() as db:
        db.add(
            NotificationPreference(
                user_id="idem-user",
                email="idem@example.com",
                enable_email=True,
                enable_webhook=False,
                enable_in_app=True,
            )
        )

    dup_event = EventEnvelope(
        event_id="evt-duplicate-777",
        event_type="trip.completed",
        payload={"trip_id": "t-777", "user_id": "idem-user", "query": "Paris", "confidence_score": 90},
    )

    async def _run():
        with patch("backend.workers.notification_worker._dispatcher.send_email", new=email_mock):
            for _ in range(5):
                await handle_notification_event(dup_event)

    asyncio.run(_run())

    assert email_mock.await_count == 1
    with get_db_session() as db:
        logs = db.execute(
            select(NotificationLog).where(NotificationLog.event_id == "evt-duplicate-777")
        ).scalars().all()
        # 1 in_app + 1 email = 2 log rows total across 5 duplicate deliveries (0 duplicates!)
        assert len(logs) == 2
        assert {row.channel for row in logs} == {"in_app", "email"}


def test_5_webhook_signature_validation_and_repeated_deliveries(tmp_path):
    """Verify HMAC-SHA256 rejects invalid secrets & tampered bodies, and deduplicates repeat webhook events."""
    payload = b'{"event_id":"wh-1","event_type":"trip.completed","trip_id":"t-1"}'
    secret = "whsec_live_998877"
    sig = sign_webhook_payload(payload, secret)

    # Valid signature passes
    assert _verify_webhook_signature(payload, sig, secret) is True
    # Wrong secret rejected
    assert _verify_webhook_signature(payload, sig, "wrong_secret") is False
    # Tampered payload rejected
    tampered = b'{"event_id":"wh-1","event_type":"trip.completed","trip_id":"t-HACKED"}'
    assert _verify_webhook_signature(tampered, sig, secret) is False

    # Repeated webhook deliveries deduplicated via idempotency lock
    reset_engine(f"sqlite:///{tmp_path / 'wh.db'}")
    init_db()
    reset_cache()
    with get_db_session() as db:
        db.add(
            NotificationPreference(
                user_id="wh-user",
                webhook_url="https://hooks.example.com/tme",
                webhook_secret=secret,
                enable_email=False,
                enable_webhook=True,
                enable_in_app=False,
            )
        )

    post_mock = AsyncMock()
    wh_event = EventEnvelope(
        event_id="evt-wh-repeat-1",
        event_type="trip.completed",
        payload={"trip_id": "t-1", "user_id": "wh-user", "query": "Kyoto", "confidence_score": 88},
    )

    async def _run():
        with patch("backend.workers.notification_worker._dispatcher.send_webhook", new=post_mock):
            await handle_notification_event(wh_event)
            await handle_notification_event(wh_event)
            await handle_notification_event(wh_event)

    asyncio.run(_run())
    assert post_mock.await_count == 1


def test_6_sse_interruption_and_reconnection_recovers_terminal_state(tmp_path):
    """Simulate client disconnecting mid-job and reconnecting after completion without hanging or losing state."""
    reset_engine(f"sqlite:///{tmp_path / 'sse.db'}")
    init_db()
    reset_cache()
    reset_event_bus()

    from backend.api.main import app

    async def _delayed_plan(_q: str, progress_cb=None):
        await asyncio.sleep(0.08)
        return {
            "plan": "### Day 1: Kyoto\nOff-beat hotel restaurant attraction metro weather 18C cost $400.",
            "validation": {"confidence_score": 89, "trustworthy": True, "uncertain_claims": [], "verified_by_tools": [], "summary": "ok"},
            "provider_used": "openai",
            "latency_ms": 80.0,
        }

    with patch("backend.agent.llm_router.LLMRouter.run_plan", side_effect=_delayed_plan):
        with TestClient(app) as client:
            resp = client.post("/api/v1/trips", json={"query": "3-day Kyoto trip", "user_id": "sse-u"})
            assert resp.status_code == 202
            trip_id = resp.json()["id"]

            # Simulate interrupted connection (client drops before waiting for stream completion)
            time.sleep(0.18)  # job completes while client is disconnected

            # Client reconnects to SSE endpoint: should immediately receive terminal `completed` event and close
            events = []
            with client.stream("GET", f"/api/v1/trips/{trip_id}/stream") as stream:
                for line in stream.iter_lines():
                    if line.startswith("data:"):
                        events.append(json.loads(line.removeprefix("data:").strip()))
            assert len(events) == 1
            assert events[0]["stage"] == "completed"
            assert events[0]["confidence_score"] == 89


def test_7_redis_unavailability_falls_back_gracefully_to_in_memory():
    """Simulate Redis connection failure on startup: CacheService degrades cleanly to in-memory store."""
    with patch("builtins.__import__", side_effect=ImportError("Simulated redis driver/network outage")):
        pass

    # Simulate redis.asyncio.from_url raising ConnectionError
    import sys
    fake_redis_mod = type(sys)("redis.asyncio")

    def _broken_from_url(*_a, **_kw):
        raise ConnectionError("Redis connection refused on 127.0.0.1:6379")

    fake_redis_mod.from_url = _broken_from_url
    with patch.dict(sys.modules, {"redis": type(sys)("redis"), "redis.asyncio": fake_redis_mod}):
        svc = CacheService(redis_url="redis://127.0.0.1:6379/0")
        assert svc._redis is None  # Cleanly degraded

        async def _verify_ops():
            await svc.set_json("k1", {"city": "Paris"}, ttl_seconds=30)
            assert await svc.get_json("k1") == {"city": "Paris"}
            allowed, rem, _ = await svc.check_rate_limit("ip:1.2.3.4", limit=2, window_seconds=60)
            assert allowed is True and rem == 1
            assert await svc.claim_idempotency_key("ev-1") is True
            assert await svc.claim_idempotency_key("ev-1") is False

        asyncio.run(_verify_ops())
