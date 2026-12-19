from __future__ import annotations

import argparse
import asyncio
import logging
import math
import statistics
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from backend.cache.redis_cache import reset_cache
from backend.core.config import get_settings
from backend.core.metrics import metrics
from backend.db.session import init_db, reset_engine
from backend.events.kafka_bus import EventBus, reset_event_bus
from backend.events.schemas import EventEnvelope


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


def summarize(label: str, latencies_ms: list[float], extra: str = "") -> dict[str, float]:
    stats = {
        "count": len(latencies_ms),
        "min": min(latencies_ms) if latencies_ms else 0.0,
        "p50": percentile(latencies_ms, 50),
        "p95": percentile(latencies_ms, 95),
        "p99": percentile(latencies_ms, 99),
        "max": max(latencies_ms) if latencies_ms else 0.0,
        "mean": statistics.mean(latencies_ms) if latencies_ms else 0.0,
    }
    print(
        f"{label:<32} | n={stats['count']:>4} | "
        f"min={stats['min']:>6.2f}ms | p50={stats['p50']:>6.2f}ms | "
        f"p95={stats['p95']:>6.2f}ms | p99={stats['p99']:>6.2f}ms | "
        f"max={stats['max']:>6.2f}ms | mean={stats['mean']:>6.2f}ms"
        + (f" | {extra}" if extra else "")
    )
    return stats


def _wait_for_trip(client: TestClient, trip_id: str, timeout_s: float = 10.0) -> tuple[dict, float]:
    start = time.perf_counter()
    deadline = start + timeout_s
    while time.perf_counter() < deadline:
        data = client.get(f"/api/v1/trips/{trip_id}").json()
        if data["status"] in ("COMPLETED", "FAILED"):
            return data, (time.perf_counter() - start) * 1000.0
        time.sleep(0.005)
    raise TimeoutError(f"Trip {trip_id} did not complete within {timeout_s}s")


def run_event_bus_benchmark(n_events: int = 1000) -> dict[str, float]:
    async def _run() -> tuple[float, int]:
        bus = EventBus("")
        await bus.start()
        received = 0
        done = asyncio.Event()

        async def _handler(_event: EventEnvelope) -> None:
            nonlocal received
            received += 1
            if received >= n_events:
                done.set()

        consumer_task = asyncio.create_task(
            bus.consume(["bench.topic"], "bench-group", _handler)
        )
        await asyncio.sleep(0.01)

        t0 = time.perf_counter()
        for i in range(n_events):
            await bus.publish(
                "bench.topic",
                EventEnvelope(event_type="bench.event", payload={"i": i}),
                key=str(i),
            )
        await asyncio.wait_for(done.wait(), timeout=15.0)
        elapsed_s = time.perf_counter() - t0
        consumer_task.cancel()
        return elapsed_s, received

    elapsed_s, received = asyncio.run(_run())
    eps = received / elapsed_s if elapsed_s > 0 else 0.0
    print(
        f"\n[EventBus Throughput]\n"
        f"  Events processed : {received}\n"
        f"  Elapsed time     : {elapsed_s * 1000:.2f} ms\n"
        f"  Throughput       : {eps:,.1f} events/sec"
    )
    return {"events": received, "elapsed_ms": elapsed_s * 1000.0, "events_per_sec": eps}


def run_local_benchmark(simulated_llm_ms: float = 50.0, health_requests: int = 200) -> None:
    print("=" * 125)
    print(f"TRAVEL-MADE-EASY SYSTEM BENCHMARK (local mode | simulated_llm={simulated_llm_ms:.0f}ms)")
    print("=" * 125)

    settings = get_settings()
    orig_rate_limit = settings.rate_limit_requests_per_minute
    settings.rate_limit_requests_per_minute = 500  # raise for latency benchmarks

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "bench.db"
        reset_engine(f"sqlite:///{db_path}")
        init_db()
        reset_cache()
        reset_event_bus()

        from backend.api.main import app

        async def _fake_run_plan(question: str, progress_cb=None):
            await asyncio.sleep(simulated_llm_ms / 1000.0)
            return {
                "plan": (
                    f"### Day 1: Explore\nItinerary for {question}.\n"
                    "### Day 2: Culture\nMuseums & food.\n"
                    "### Day 3: Off-beat\nHidden gems."
                ),
                "validation": {
                    "confidence_score": 86,
                    "trustworthy": True,
                    "uncertain_claims": [],
                    "verified_by_tools": ["weather", "places"],
                    "summary": "Grounded benchmark itinerary.",
                },
                "provider_used": "openai",
                "latency_ms": simulated_llm_ms,
            }

        with patch("backend.agent.llm_router.LLMRouter.run_plan", side_effect=_fake_run_plan):
            with TestClient(app) as client:
                logging.getLogger("httpx").setLevel(logging.WARNING)
                # Warm up notification preference
                client.put(
                    "/api/v1/notifications/preferences",
                    json={
                        "user_id": "bench-user",
                        "email": "bench@example.com",
                        "enable_email": False,
                        "enable_webhook": False,
                        "enable_in_app": True,
                    },
                )

                print("\n[Latency Breakdown]")
                print("-" * 125)

                # 1. Health endpoint latency & RPS
                health_lat: list[float] = []
                t_health_start = time.perf_counter()
                for _ in range(health_requests):
                    t0 = time.perf_counter()
                    r = client.get("/health")
                    assert r.status_code == 200
                    health_lat.append((time.perf_counter() - t0) * 1000.0)
                health_rps = health_requests / (time.perf_counter() - t_health_start)
                summarize("GET /health", health_lat, extra=f"throughput={health_rps:,.1f} RPS")

                # 2. Cold (cache miss) ingestion + end-to-end completion latency
                cold_ingest_lat: list[float] = []
                cold_e2e_lat: list[float] = []
                completed_ids: list[str] = []
                n_cold = 10
                for i in range(n_cold):
                    query = f"3-day trip to City-{i}"
                    t0 = time.perf_counter()
                    resp = client.post("/api/v1/trips", json={"query": query, "user_id": "bench-user"})
                    assert resp.status_code == 202
                    ingest_ms = (time.perf_counter() - t0) * 1000.0
                    cold_ingest_lat.append(ingest_ms)

                    trip_id = resp.json()["id"]
                    data, wait_ms = _wait_for_trip(client, trip_id)
                    assert data["status"] == "COMPLETED"
                    assert data["cache_hit"] is False
                    cold_e2e_lat.append(ingest_ms + wait_ms)
                    completed_ids.append(trip_id)

                summarize("POST /trips (202 enqueue)", cold_ingest_lat)
                cold_stats = summarize("Trip E2E (Cold / Miss)", cold_e2e_lat)

                # 3. Warm (L2 cache hit) end-to-end completion latency
                warm_e2e_lat: list[float] = []
                cache_hits = 0
                for i in range(n_cold):
                    query = f"3-day trip to City-{i}"
                    t0 = time.perf_counter()
                    resp = client.post("/api/v1/trips", json={"query": query, "user_id": "bench-user"})
                    assert resp.status_code == 202
                    data, _ = _wait_for_trip(client, resp.json()["id"])
                    warm_e2e_lat.append((time.perf_counter() - t0) * 1000.0)
                    if data["cache_hit"]:
                        cache_hits += 1

                warm_stats = summarize(
                    "Trip E2E (Warm / Cache Hit)",
                    warm_e2e_lat,
                    extra=f"hit_rate={cache_hits / n_cold * 100:.0f}%",
                )

                # 4. Concurrent burst (same destination -> cache/singleflight)
                burst_n = 20
                burst_lat: list[float] = []
                t_burst_start = time.perf_counter()

                def _submit_one(_idx: int) -> float:
                    ts = time.perf_counter()
                    r = client.post(
                        "/api/v1/trips",
                        json={"query": "3-day trip to City-0", "user_id": "bench-user"},
                    )
                    assert r.status_code == 202
                    return (time.perf_counter() - ts) * 1000.0

                with ThreadPoolExecutor(max_workers=10) as pool:
                    burst_lat = list(pool.map(_submit_one, range(burst_n)))
                burst_rps = burst_n / (time.perf_counter() - t_burst_start)
                summarize("POST /trips (10-worker burst)", burst_lat, extra=f"ingest={burst_rps:,.1f} RPS")

                # 5. ICS Export latency
                ics_lat: list[float] = []
                for trip_id in completed_ids:
                    t0 = time.perf_counter()
                    r = client.get(f"/api/v1/trips/{trip_id}/export/ics")
                    assert r.status_code == 200
                    ics_lat.append((time.perf_counter() - t0) * 1000.0)
                summarize("GET /trips/{id}/export/ics", ics_lat)

                # 6. Notification delivery check
                time.sleep(0.1)
                notif_logs = client.get("/api/v1/notifications/bench-user", params={"limit": 100}).json()

                # 7. Rate limiter verification
                settings.rate_limit_requests_per_minute = 5
                reset_cache()
                allowed_count = 0
                rejected_count = 0
                for i in range(10):
                    r = client.post("/api/v1/trips", json={"query": f"Rate test {i}", "user_id": "rl-user"})
                    if r.status_code == 202:
                        allowed_count += 1
                    elif r.status_code == 429:
                        rejected_count += 1

                # Summary metrics
                speedup = (
                    cold_stats["p50"] / warm_stats["p50"]
                    if warm_stats["p50"] > 0
                    else 0.0
                )
                saved_ms = cold_stats["p50"] - warm_stats["p50"]
                print("\n[Cache, Notification & Rate-Limit Summary]")
                print("-" * 125)
                print(f"  Cache Hit Rate (warm pass)   : {cache_hits}/{n_cold} ({cache_hits / n_cold * 100:.1f}%)")
                print(f"  Cold vs Warm p50 Speedup     : {speedup:.2f}x faster ({saved_ms:.2f} ms saved/request)")
                print(f"  In-App Notifications Logged  : {len(notif_logs)}")
                print(f"  Rate Limiter (limit=5/min)   : {allowed_count} allowed / {rejected_count} rejected (429)")

                # Prometheus snippet
                prom_lines = [
                    line for line in metrics.render_prometheus().splitlines()
                    if line.startswith(("tme_cache_requests_total", "tme_plans_generated_total", "tme_events_published_total", "tme_rate_limited_total"))
                ]
                print("\n[Prometheus Metrics Snapshot]")
                print("-" * 125)
                for line in prom_lines:
                    print(f"  {line}")

    settings.rate_limit_requests_per_minute = orig_rate_limit
    run_event_bus_benchmark(n_events=1000)
    print("=" * 125)


def run_live_benchmark(base_url: str, n_requests: int = 50) -> None:
    import httpx

    base_url = base_url.rstrip("/")
    print(f"Running live HTTP benchmark against {base_url} (n={n_requests})")
    with httpx.Client(timeout=30.0) as client:
        lat: list[float] = []
        t0_all = time.perf_counter()
        for _ in range(n_requests):
            t0 = time.perf_counter()
            r = client.get(f"{base_url}/health")
            r.raise_for_status()
            lat.append((time.perf_counter() - t0) * 1000.0)
        rps = n_requests / (time.perf_counter() - t0_all)
        summarize("LIVE GET /health", lat, extra=f"throughput={rps:,.1f} RPS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark Travel-Made-Easy latency and throughput")
    parser.add_argument("--live-url", default="", help="Optional live backend URL (e.g. http://localhost:8000)")
    parser.add_argument("--llm-ms", type=float, default=50.0, help="Simulated LLM latency in ms for local mode")
    parser.add_argument("--health-n", type=int, default=200, help="Number of /health requests to sample")
    args = parser.parse_args()

    if args.live_url:
        run_live_benchmark(args.live_url, n_requests=args.health_n)
    else:
        run_local_benchmark(simulated_llm_ms=args.llm_ms, health_requests=args.health_n)
