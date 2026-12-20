"""
Multi-Minute Sustained HTTP Load Test (1, 10, 25 VUs x 2 Independent Runs + Warm-Up).

Each configuration runs against an isolated Uvicorn TCP server process (SQLite WAL + NullPool)
with an explicit unmeasured warm-up window, followed by sustained load measurement.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import platform
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import httpx


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * (p / 100.0)
    f, c = math.floor(k), math.ceil(k)
    return s[int(k)] if f == c else s[f] * (c - k) + s[c] * (k - f)


def _server_rusage(base_url: str) -> tuple[float, float]:
    r = httpx.get(f"{base_url}/__bench_rusage", timeout=10.0).json()
    return float(r["rss_mb"]), float(r["cpu_s"])


@contextmanager
def _isolated_server() -> Iterator[str]:
    port = _free_port()
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "sustained.db"
        runner = Path(tmpdir) / "run_server.py"
        runner.write_text(
            f"""
import asyncio, resource, sys
import uvicorn
from backend.agent.llm_router import LLMRouter
from backend.api.main import app

async def _fast_mock(self, question: str, progress_cb=None):
    await asyncio.sleep(0.005)
    return {{
        "plan": "### Day 1: Bench\\nOff-beat hotel restaurant attraction metro weather 22C cost $200.",
        "validation": {{"confidence_score": 85, "trustworthy": True, "uncertain_claims": [], "verified_by_tools": ["weather"], "summary": "ok"}},
        "provider_used": "openai",
        "latency_ms": 5.0,
    }}

LLMRouter.run_plan = _fast_mock

@app.get("/__bench_rusage")
async def _bench_rusage():
    ru = resource.getrusage(resource.RUSAGE_SELF)
    rss_mb = (ru.ru_maxrss / (1024 * 1024)) if sys.platform == "darwin" else (ru.ru_maxrss / 1024)
    return {{"rss_mb": rss_mb, "cpu_s": ru.ru_utime + ru.ru_stime}}

uvicorn.run(app, host="127.0.0.1", port={port}, log_level="error")
""",
            encoding="utf-8",
        )
        env = os.environ.copy()
        env["DATABASE_URL"] = f"sqlite:///{db_path}"
        env["RATE_LIMIT_PER_MINUTE"] = "1000000"
        env["LOG_LEVEL"] = "ERROR"
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])

        proc = subprocess.Popen(
            [sys.executable, str(runner)],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        base_url = f"http://127.0.0.1:{port}"
        try:
            for _ in range(50):
                try:
                    if httpx.get(f"{base_url}/health", timeout=1.0).status_code == 200:
                        break
                except Exception:
                    time.sleep(0.1)
            yield base_url
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()


async def _run_stage(
    base_url: str,
    concurrency: int,
    warmup_s: float,
    duration_s: float,
    run_idx: int,
) -> dict[str, Any]:
    latencies_ms: list[float] = []
    errors = 0
    total = 0
    slow_500ms = 0
    slow_1000ms = 0

    limits = httpx.Limits(max_connections=concurrency + 15, max_keepalive_connections=concurrency + 10)
    async with httpx.AsyncClient(base_url=base_url, timeout=15.0, limits=limits) as client:
        # 1. Warm-up window (discarded)
        warmup_end = time.perf_counter() + warmup_s

        async def _warmup_worker(w_id: int) -> None:
            i = 0
            while time.perf_counter() < warmup_end:
                try:
                    await client.post(
                        "/api/v1/trips",
                        json={"query": f"Warmup trip {w_id}-{i % 15}", "user_id": f"warm-{w_id}"},
                    )
                except Exception:
                    pass
                i += 1

        await asyncio.gather(*[_warmup_worker(w) for w in range(concurrency)])

        # 2. Measured sustained window
        rss_start, cpu_start = _server_rusage(base_url)
        peak_rss = rss_start
        wall_start = time.perf_counter()
        measure_end = wall_start + duration_s

        async def _worker(w_id: int) -> None:
            nonlocal errors, total, slow_500ms, slow_1000ms
            i = 0
            while time.perf_counter() < measure_end:
                t0 = time.perf_counter()
                try:
                    r = await client.post(
                        "/api/v1/trips",
                        json={"query": f"3-day trip to City-{w_id}-{i % 20}", "user_id": f"vu-{w_id}"},
                    )
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    total += 1
                    if r.status_code == 202:
                        latencies_ms.append(elapsed_ms)
                        if elapsed_ms >= 500.0:
                            slow_500ms += 1
                        if elapsed_ms >= 1000.0:
                            slow_1000ms += 1
                    else:
                        errors += 1
                except Exception:
                    total += 1
                    errors += 1
                i += 1

        async def _sampler() -> None:
            nonlocal peak_rss
            while time.perf_counter() < measure_end:
                try:
                    r = await client.get("/__bench_rusage")
                    if r.status_code == 200:
                        peak_rss = max(peak_rss, float(r.json()["rss_mb"]))
                except Exception:
                    pass
                await asyncio.sleep(1.0)

        await asyncio.gather(*[_worker(w) for w in range(concurrency)], _sampler())

    wall_elapsed = time.perf_counter() - wall_start
    rss_end, cpu_end = _server_rusage(base_url)
    peak_rss = max(peak_rss, rss_end)
    cpu_pct = ((cpu_end - cpu_start) / wall_elapsed) * 100.0 if wall_elapsed > 0 else 0.0

    return {
        "concurrency": concurrency,
        "run": run_idx,
        "warmup_s": warmup_s,
        "duration_s": round(wall_elapsed, 2),
        "total_requests": total,
        "failed_requests": errors,
        "error_rate_pct": round((errors / total * 100.0) if total else 0.0, 3),
        "throughput_rps": round(total / wall_elapsed, 1),
        "p50_ms": round(_pct(latencies_ms, 50), 2),
        "p95_ms": round(_pct(latencies_ms, 95), 2),
        "p99_ms": round(_pct(latencies_ms, 99), 2),
        "max_ms": round(max(latencies_ms) if latencies_ms else 0.0, 2),
        "slow_ge_500ms": slow_500ms,
        "slow_ge_1000ms": slow_1000ms,
        "server_cpu_pct": round(cpu_pct, 1),
        "server_peak_rss_mb": round(peak_rss, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration-s", type=float, default=60.0, help="Duration per independent run (seconds)")
    parser.add_argument("--warmup-s", type=float, default=10.0, help="Warm-up duration per run (seconds)")
    parser.add_argument("--runs", type=int, default=2, help="Independent runs per concurrency level")
    args = parser.parse_args()

    all_runs: list[dict[str, Any]] = []
    aggregates: list[dict[str, Any]] = []

    for vus in (1, 10, 25):
        tier_runs = []
        for run_idx in range(1, args.runs + 1):
            with _isolated_server() as base_url:
                res = asyncio.run(
                    _run_stage(
                        base_url=base_url,
                        concurrency=vus,
                        warmup_s=args.warmup_s,
                        duration_s=args.duration_s,
                        run_idx=run_idx,
                    )
                )
                tier_runs.append(res)
                all_runs.append(res)
                print(
                    f"[VUs={vus:>2} | Run {run_idx}] dur={res['duration_s']:>5.1f}s | reqs={res['total_requests']:>6} | "
                    f"err={res['error_rate_pct']:>5.2f}% | RPS={res['throughput_rps']:>6.1f} | "
                    f"p50={res['p50_ms']:>6.2f}ms | p95={res['p95_ms']:>6.2f}ms | p99={res['p99_ms']:>7.2f}ms | "
                    f"slow>=1s={res['slow_ge_1000ms']} | CPU={res['server_cpu_pct']:>5.1f}% | RSS={res['server_peak_rss_mb']:>5.1f}MB",
                    flush=True,
                )

        aggregates.append({
            "concurrency": vus,
            "runs": args.runs,
            "total_measured_duration_s": round(sum(r["duration_s"] for r in tier_runs), 1),
            "total_requests": sum(r["total_requests"] for r in tier_runs),
            "mean_rps": round(statistics.mean(r["throughput_rps"] for r in tier_runs), 1),
            "mean_p50_ms": round(statistics.mean(r["p50_ms"] for r in tier_runs), 2),
            "mean_p95_ms": round(statistics.mean(r["p95_ms"] for r in tier_runs), 2),
            "mean_p99_ms": round(statistics.mean(r["p99_ms"] for r in tier_runs), 2),
            "max_error_rate_pct": max(r["error_rate_pct"] for r in tier_runs),
            "mean_cpu_pct": round(statistics.mean(r["server_cpu_pct"] for r in tier_runs), 1),
            "max_rss_mb": max(r["server_peak_rss_mb"] for r in tier_runs),
        })

    evidence_dir = Path(__file__).resolve().parents[2] / "docs" / "evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "endpoint": "POST /api/v1/trips (202 Accepted acknowledgement)",
        "test_environment": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "cpu_count": os.cpu_count(),
            "database": "SQLite (WAL + NullPool) — local test harness only",
            "server": "Single-worker Uvicorn over loopback TCP",
        },
        "config": {"warmup_s": args.warmup_s, "duration_per_run_s": args.duration_s, "runs_per_tier": args.runs},
        "aggregates": aggregates,
        "runs": all_runs,
    }
    (evidence_dir / "sustained_load_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\nSaved raw results to docs/evidence/sustained_load_results.json")


if __name__ == "__main__":
    main()
