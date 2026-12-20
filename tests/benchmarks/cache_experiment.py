from __future__ import annotations

import asyncio
import json
import math
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from backend.cache.redis_cache import get_cache, reset_cache
from backend.core.config import get_settings
from backend.db.session import init_db, reset_engine
from backend.events.kafka_bus import reset_event_bus

FIFTY_QUERIES = [
    f"{days}-day {style} trip to {city} with {budget} budget breakdown"
    for idx, (city, days, style, budget) in enumerate(
        [
            ("Paris", 4, "cultural", "mid-range"),
            ("Tokyo", 5, "foodie", "mid-range"),
            ("Jaipur", 2, "heritage", "budget"),
            ("Bali", 4, "relaxing", "mid-range"),
            ("Rome", 3, "history", "mid-range"),
            ("Kyoto", 4, "temples and tea", "mid-range"),
            ("London", 4, "museums", "luxury"),
            ("Barcelona", 3, "architecture", "mid-range"),
            ("New York", 5, "urban", "luxury"),
            ("Bangkok", 4, "street food", "budget"),
            ("Istanbul", 4, "bazaars", "mid-range"),
            ("Singapore", 3, "modern", "luxury"),
            ("Lisbon", 3, "coastal", "budget"),
            ("Seoul", 5, "k-culture", "mid-range"),
            ("Prague", 3, "old town", "budget"),
            ("Amsterdam", 3, "canals", "mid-range"),
            ("Vienna", 3, "classical", "mid-range"),
            ("Dubai", 4, "desert and skyline", "luxury"),
            ("Sydney", 5, "harbour", "mid-range"),
            ("Cairo", 4, "ancient", "budget"),
            ("Athens", 3, "mythology", "budget"),
            ("Dublin", 3, "literary", "mid-range"),
            ("Edinburgh", 3, "castles", "mid-range"),
            ("Zurich", 3, "alpine", "luxury"),
            ("Hanoi", 4, "local street food", "budget"),
            ("Taipei", 4, "night markets", "mid-range"),
            ("Udaipur", 3, "lakeside", "mid-range"),
            ("Goa", 4, "beaches", "budget"),
            ("Kochi", 3, "backwaters", "budget"),
            ("Reykjavik", 4, "northern lights", "luxury"),
            ("Copenhagen", 3, "design", "luxury"),
            ("Stockholm", 3, "archipelago", "mid-range"),
            ("Budapest", 3, "thermal baths", "budget"),
            ("Krakow", 3, "historic", "budget"),
            ("Florence", 3, "renaissance", "mid-range"),
            ("Venice", 2, "lagoon", "luxury"),
            ("Milan", 2, "fashion and art", "luxury"),
            ("Madrid", 3, "tapas", "mid-range"),
            ("Seville", 3, "flamenco", "budget"),
            ("Marrakech", 4, "medina", "budget"),
            ("Cape Town", 5, "coastal nature", "mid-range"),
            ("Vancouver", 4, "outdoors", "mid-range"),
            ("Montreal", 3, "culinary", "mid-range"),
            ("Mexico City", 4, "art and tacos", "budget"),
            ("Buenos Aires", 4, "tango and steak", "budget"),
            ("Lima", 3, "gastronomy", "mid-range"),
            ("Cusco", 4, "andean heritage", "budget"),
            ("Auckland", 4, "harbour nature", "mid-range"),
            ("Queenstown", 4, "adventure", "luxury"),
            (" Kuala Lumpur", 3, "hawker food", "budget"),
        ]
    )
]


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * (p / 100.0)
    f, c = math.floor(k), math.ceil(k)
    return s[int(k)] if f == c else s[f] * (c - k) + s[c] * (k - f)


def _wait_trip(client: TestClient, trip_id: str, timeout_s: float = 10.0) -> dict[str, Any]:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        data = client.get(f"/api/v1/trips/{trip_id}").json()
        if data["status"] in ("COMPLETED", "FAILED"):
            return data
        time.sleep(0.004)
    raise TimeoutError(f"Trip {trip_id} timed out")


def main() -> None:
    assert len(FIFTY_QUERIES) == 50
    settings = get_settings()
    orig_rl = settings.rate_limit_requests_per_minute
    settings.rate_limit_requests_per_minute = 100000

    llm_invocations = 0
    version_tag = "v1"

    async def _counted_llm(_self, question: str, progress_cb=None):
        nonlocal llm_invocations
        llm_invocations += 1
        await asyncio.sleep(0.050)  # Controlled 50ms simulated LLM compute latency
        return {
            "plan": (
                f"## Mainstream Itinerary ({version_tag})\n### Day 1: Highlights\n"
                f"Itinerary for {question}. Hotel: Central Stay ($140/night). "
                "Restaurants: Local Bistro ($25). Attractions: Old Town Museum. "
                "Transport: Metro. Weather: 20-25°C sunny.\n"
                "## Off-Beat Local Itinerary\nHidden courtyard cafes.\n"
                "Cost Breakdown: Total $500 (~$167/day)."
            ),
            "validation": {
                "confidence_score": 86,
                "trustworthy": True,
                "uncertain_claims": [],
                "verified_by_tools": ["weather", "places"],
                "summary": "Grounded plan.",
            },
            "provider_used": "openai",
            "latency_ms": 50.0,
        }

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "cache_exp.db"
        reset_engine(f"sqlite:///{db_path}")
        init_db()
        reset_cache()
        reset_event_bus()

        from backend.agent.llm_router import LLMRouter
        from backend.api.main import app

        orig_run = LLMRouter.run_plan
        LLMRouter.run_plan = _counted_llm
        try:
            with TestClient(app) as client:
                def _run_batch(label: str, force_refresh: bool) -> dict[str, Any]:
                    nonlocal llm_invocations
                    before_calls = llm_invocations
                    latencies: list[float] = []
                    hits = 0
                    misses = 0
                    for q in FIFTY_QUERIES:
                        t0 = time.perf_counter()
                        r = client.post(
                            "/api/v1/trips",
                            json={"query": q, "user_id": "cache-bench", "force_refresh": force_refresh},
                        )
                        assert r.status_code == 202
                        done = _wait_trip(client, r.json()["id"])
                        elapsed_ms = (time.perf_counter() - t0) * 1000.0
                        assert done["status"] == "COMPLETED"
                        latencies.append(elapsed_ms)
                        if done["cache_hit"]:
                            hits += 1
                        else:
                            misses += 1
                    calls_used = llm_invocations - before_calls
                    avoided_per_100 = round(((len(FIFTY_QUERIES) - calls_used) / len(FIFTY_QUERIES)) * 100.0, 1)
                    return {
                        "experiment": label,
                        "queries": len(FIFTY_QUERIES),
                        "cache_hits": hits,
                        "cache_misses": misses,
                        "hit_rate_pct": round(hits / len(FIFTY_QUERIES) * 100.0, 1),
                        "llm_calls_made": calls_used,
                        "llm_calls_avoided_per_100": avoided_per_100,
                        "p50_ms": round(_pct(latencies, 50), 2),
                        "p95_ms": round(_pct(latencies, 95), 2),
                        "p99_ms": round(_pct(latencies, 99), 2),
                        "mean_ms": round(statistics.mean(latencies), 2),
                    }

                # Exp 1: Cold Cache (first-time queries)
                exp_cold = _run_batch("1. Cold Cache (first-time)", force_refresh=False)
                # Exp 2: Warm Cache (identical 50 repeat queries)
                exp_warm = _run_batch("2. Warm Cache (repeat)", force_refresh=False)
                # Exp 3: Cache Disabled (force_refresh=True baseline)
                exp_disabled = _run_batch("3. Cache Disabled (force_refresh)", force_refresh=True)

                # Test A: Explicit Cache Invalidation / Refresh overwrites stale value
                test_q = FIFTY_QUERIES[0]
                version_tag = "v2-refreshed"
                r_inv = client.post(
                    "/api/v1/trips",
                    json={"query": test_q, "user_id": "cache-bench", "force_refresh": True},
                )
                d_inv = _wait_trip(client, r_inv.json()["id"])
                r_after_inv = client.post(
                    "/api/v1/trips",
                    json={"query": test_q, "user_id": "cache-bench", "force_refresh": False},
                )
                d_after_inv = _wait_trip(client, r_after_inv.json()["id"])
                invalidation_ok = (
                    d_inv["cache_hit"] is False
                    and "v2-refreshed" in d_inv["markdown_plan"]
                    and d_after_inv["cache_hit"] is True
                    and "v2-refreshed" in d_after_inv["markdown_plan"]
                )

                # Test B: TTL Expiration prevents stale results after expiry
                orig_ttl = settings.cache_ttl_plan
                settings.cache_ttl_plan = 1  # 1-second TTL
                ttl_q = "2-day special TTL expiry test trip to Bruges"
                version_tag = "ttl-initial"
                c_before = llm_invocations
                d1 = _wait_trip(
                    client,
                    client.post("/api/v1/trips", json={"query": ttl_q, "user_id": "ttl-u"}).json()["id"],
                )
                # Immediate read within TTL -> cache hit, 0 extra LLM calls
                d2 = _wait_trip(
                    client,
                    client.post("/api/v1/trips", json={"query": ttl_q, "user_id": "ttl-u"}).json()["id"],
                )
                time.sleep(1.15)  # Wait past 1s TTL
                version_tag = "ttl-fresh-after-expiry"
                d3 = _wait_trip(
                    client,
                    client.post("/api/v1/trips", json={"query": ttl_q, "user_id": "ttl-u"}).json()["id"],
                )
                c_after = llm_invocations
                settings.cache_ttl_plan = orig_ttl
                ttl_expiry_ok = (
                    d1["cache_hit"] is False
                    and d2["cache_hit"] is True
                    and "ttl-initial" in d2["markdown_plan"]
                    and d3["cache_hit"] is False
                    and "ttl-fresh-after-expiry" in d3["markdown_plan"]
                    and (c_after - c_before) == 2
                )

                summary = {
                    "experiments": [exp_cold, exp_warm, exp_disabled],
                    "speedup_cold_vs_warm_p50": round(exp_cold["p50_ms"] / exp_warm["p50_ms"], 2),
                    "speedup_disabled_vs_warm_p50": round(exp_disabled["p50_ms"] / exp_warm["p50_ms"], 2),
                    "invalidation_verified": invalidation_ok,
                    "ttl_expiry_verified": ttl_expiry_ok,
                }

                print("=" * 130)
                print("PILLAR 2: CONTROLLED 3-WAY CACHING EXPERIMENT (N=50 Identical Queries per Experiment, 50ms Simulated LLM)")
                print("=" * 130)
                for e in summary["experiments"]:
                    print(
                        f"{e['experiment']:<34} | n={e['queries']:>2} | hits={e['cache_hits']:>2} ({e['hit_rate_pct']:>5.1f}%) | "
                        f"LLM calls={e['llm_calls_made']:>2} | avoided/100={e['llm_calls_avoided_per_100']:>5.1f} | "
                        f"p50={e['p50_ms']:>6.2f}ms | p95={e['p95_ms']:>6.2f}ms | p99={e['p99_ms']:>6.2f}ms"
                    )
                print("-" * 130)
                print(
                    f"Cold->Warm p50 Speedup: {summary['speedup_cold_vs_warm_p50']}x | "
                    f"Disabled->Warm p50 Speedup: {summary['speedup_disabled_vs_warm_p50']}x | "
                    f"Force-Refresh Invalidation OK: {invalidation_ok} | TTL Stale-Expiry OK: {ttl_expiry_ok}"
                )
                print("=" * 130)

                out_file = Path(__file__).resolve().parent / "results_pillar2.json"
                out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        finally:
            LLMRouter.run_plan = orig_run
            settings.rate_limit_requests_per_minute = orig_rl


if __name__ == "__main__":
    main()
