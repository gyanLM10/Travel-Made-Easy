"""
Live Production Cache Experiment on Render (N = 30 Representative Queries).

Measures real public-internet Cold (force_refresh=True) vs Warm (Redis cache hit)
end-to-end latency on https://tme-api.onrender.com while respecting the production
10 req/min rate limiter, and saves timestamped raw JSON evidence to docs/evidence/.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

BASE_URL = "https://tme-api.onrender.com"

THIRTY_LIVE_QUERIES = [
    "2-day budget trip to Jaipur with heritage hotels",
    "3-day cultural trip to Paris with budget breakdown",
    "3-day food and temple trip to Kyoto",
    "2-day weekend trip to Rome with walking route",
    "3-day relaxing beach trip to Goa on a budget",
    "3-day city trip to Singapore with street food",
    "2-day art and canal trip to Amsterdam",
    "3-day historic trip to Prague with budget",
    "3-day coastal trip to Lisbon with trams",
    "2-day museum trip to London with budget in GBP",
    "3-day bazaars and food trip to Istanbul",
    "3-day lakes and palaces trip to Udaipur",
    "3-day street food trip to Bangkok",
    "3-day architecture trip to Barcelona",
    "3-day classical music and cafe trip to Vienna",
    "2-day castles and pubs trip to Edinburgh",
    "3-day alpine lake trip to Zurich",
    "3-day night markets trip to Taipei",
    "3-day k-culture and food trip to Seoul",
    "3-day renaissance art trip to Florence",
    "2-day lagoon and islands trip to Venice",
    "3-day tapas and plazas trip to Madrid",
    "3-day flamenco and gardens trip to Seville",
    "3-day thermal baths trip to Budapest",
    "3-day old town trip to Krakow",
    "3-day literary pubs trip to Dublin",
    "3-day harbour and beaches trip to Sydney",
    "3-day desert and skyline trip to Dubai",
    "3-day backwaters trip to Kochi",
    "3-day local food trip to Hanoi",
]


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * (p / 100.0)
    f, c = math.floor(k), math.ceil(k)
    return s[int(k)] if f == c else s[f] * (c - k) + s[c] * (k - f)


async def _poll_until_done(
    client: httpx.AsyncClient, trip_id: str, submitted_at: float, timeout_s: float = 150.0
) -> dict[str, Any]:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        try:
            r = await client.get(f"{BASE_URL}/api/v1/trips/{trip_id}")
            if r.status_code == 200:
                data = r.json()
                if data["status"] in ("COMPLETED", "FAILED"):
                    return {
                        "trip_id": trip_id,
                        "status": data["status"],
                        "cache_hit": data.get("cache_hit", False),
                        "provider_used": data.get("provider_used"),
                        "confidence_score": data.get("confidence_score"),
                        "server_latency_ms": data.get("latency_ms"),
                        "client_e2e_ms": round((time.perf_counter() - submitted_at) * 1000.0, 2),
                        "error_message": data.get("error_message"),
                    }
        except Exception:
            pass
        await asyncio.sleep(1.0)
    return {
        "trip_id": trip_id,
        "status": "TIMEOUT",
        "cache_hit": False,
        "client_e2e_ms": round((time.perf_counter() - submitted_at) * 1000.0, 2),
    }


async def _run_phase(
    client: httpx.AsyncClient,
    queries: list[str],
    force_refresh: bool,
    pace_s: float,
    label: str,
) -> list[dict[str, Any]]:
    print(f"\n--- Phase: {label} (n={len(queries)}, pace={pace_s}s to stay within 10 req/min limit) ---", flush=True)
    poll_tasks: list[asyncio.Task] = []

    for idx, q in enumerate(queries, 1):
        t0 = time.perf_counter()
        resp = await client.post(
            f"{BASE_URL}/api/v1/trips",
            json={"query": q, "user_id": "live-cache-exp", "force_refresh": force_refresh},
        )
        # If rate-limited unexpectedly, honor Retry-After and retry once
        if resp.status_code == 429:
            retry_after = int(resp.headers.get("Retry-After", "15"))
            print(f"  [{idx:>2}/{len(queries)}] Hit 429; sleeping {retry_after}s...", flush=True)
            await asyncio.sleep(retry_after + 1)
            t0 = time.perf_counter()
            resp = await client.post(
                f"{BASE_URL}/api/v1/trips",
                json={"query": q, "user_id": "live-cache-exp", "force_refresh": force_refresh},
            )

        enqueue_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if resp.status_code != 202:
            print(f"  [{idx:>2}/{len(queries)}] FAILED enqueue ({resp.status_code})", flush=True)
            continue
        trip_id = resp.json()["id"]
        print(f"  [{idx:>2}/{len(queries)}] Enqueued {trip_id[:8]} ({enqueue_ms}ms) — '{q[:42]}'", flush=True)
        task = asyncio.create_task(_poll_until_done(client, trip_id, t0))
        task._meta = (q, enqueue_ms)  # type: ignore[attr-defined]
        poll_tasks.append(task)

        if idx < len(queries):
            await asyncio.sleep(pace_s)

    results = []
    for task in poll_tasks:
        res = await task
        q, enq_ms = task._meta  # type: ignore[attr-defined]
        res["query"] = q
        res["enqueue_ms"] = enq_ms
        results.append(res)
    return results


async def run_experiment(n_queries: int, pace_s: float) -> None:
    queries = THIRTY_LIVE_QUERIES[:n_queries]
    async with httpx.AsyncClient(timeout=90.0) as client:
        # Wake up Render instance
        print(f"Waking up {BASE_URL}...", flush=True)
        h = await client.get(f"{BASE_URL}/health")
        ready = await client.get(f"{BASE_URL}/ready")
        print(f"Health={h.status_code}, Ready={ready.json()}", flush=True)

        cold_results = await _run_phase(client, queries, force_refresh=True, pace_s=pace_s, label="COLD (force_refresh=True)")
        warm_results = await _run_phase(client, queries, force_refresh=False, pace_s=pace_s, label="WARM (Redis Cache)")

        metrics_after = (await client.get(f"{BASE_URL}/metrics")).text

    cold_ok = [r for r in cold_results if r["status"] == "COMPLETED"]
    warm_ok = [r for r in warm_results if r["status"] == "COMPLETED"]
    cold_lat = [r["client_e2e_ms"] for r in cold_ok]
    warm_lat = [r["client_e2e_ms"] for r in warm_ok]
    warm_hits = sum(1 for r in warm_ok if r["cache_hit"])

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "target_url": BASE_URL,
        "ready_state": ready.json(),
        "n_queries": n_queries,
        "cold": {
            "completed": len(cold_ok),
            "failed_or_timeout": len(cold_results) - len(cold_ok),
            "p50_ms": round(_pct(cold_lat, 50), 1),
            "p95_ms": round(_pct(cold_lat, 95), 1),
            "mean_ms": round(statistics.mean(cold_lat), 1) if cold_lat else 0.0,
            "enqueue_p50_ms": round(_pct([r["enqueue_ms"] for r in cold_ok], 50), 1),
        },
        "warm": {
            "completed": len(warm_ok),
            "failed_or_timeout": len(warm_results) - len(warm_ok),
            "cache_hits": warm_hits,
            "hit_rate_pct": round((warm_hits / len(warm_ok) * 100.0) if warm_ok else 0.0, 1),
            "p50_ms": round(_pct(warm_lat, 50), 1),
            "p95_ms": round(_pct(warm_lat, 95), 1),
            "mean_ms": round(statistics.mean(warm_lat), 1) if warm_lat else 0.0,
            "enqueue_p50_ms": round(_pct([r["enqueue_ms"] for r in warm_ok], 50), 1),
        },
        "speedup_p50": round(_pct(cold_lat, 50) / _pct(warm_lat, 50), 2) if warm_lat and _pct(warm_lat, 50) > 0 else 0.0,
        "speedup_p95": round(_pct(cold_lat, 95) / _pct(warm_lat, 95), 2) if warm_lat and _pct(warm_lat, 95) > 0 else 0.0,
        "prometheus_token_and_cache_lines": [
            line for line in metrics_after.splitlines()
            if line.startswith(("tme_cache_requests_total", "tme_llm_tokens_total", "tme_llm_cost_usd_total", "tme_plans_generated_total"))
        ],
        "raw_cold": cold_results,
        "raw_warm": warm_results,
    }

    evidence_dir = Path(__file__).resolve().parents[2] / "docs" / "evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    out_path = evidence_dir / "live_render_cache_30.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 115)
    print(f"TASK 3: LIVE RENDER CACHE EXPERIMENT SUMMARY (n={n_queries} queries)")
    print("=" * 115)
    print(f"  COLD: completed={summary['cold']['completed']}/{n_queries} | p50={summary['cold']['p50_ms']}ms | p95={summary['cold']['p95_ms']}ms | mean={summary['cold']['mean_ms']}ms")
    print(f"  WARM: completed={summary['warm']['completed']}/{n_queries} | hits={warm_hits} ({summary['warm']['hit_rate_pct']}%) | p50={summary['warm']['p50_ms']}ms | p95={summary['warm']['p95_ms']}ms | mean={summary['warm']['mean_ms']}ms")
    print(f"  LIVE SPEEDUP: p50={summary['speedup_p50']}x | p95={summary['speedup_p95']}x")
    print("=" * 115)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--pace-s", type=float, default=6.5)
    args = parser.parse_args()
    asyncio.run(run_experiment(n_queries=args.n, pace_s=args.pace_s))
