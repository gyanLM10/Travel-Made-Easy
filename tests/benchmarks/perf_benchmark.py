from __future__ import annotations

import asyncio
import json
import math
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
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
def _isolated_uvicorn_server() -> Iterator[str]:
    port = _free_port()
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "perf.db"
        runner_script = Path(tmpdir) / "run_bench_server.py"
        runner_script.write_text(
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
        env["RATE_LIMIT_PER_MINUTE"] = "100000"
        env["LOG_LEVEL"] = "ERROR"
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])

        proc = subprocess.Popen(
            [sys.executable, str(runner_script)],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        base_url = f"http://127.0.0.1:{port}"
        try:
            for _ in range(40):
                try:
                    if httpx.get(f"{base_url}/health", timeout=1.0).status_code == 200:
                        break
                except Exception:
                    time.sleep(0.1)
            yield base_url
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()


async def _run_sustained_load(
    base_url: str,
    endpoint: str,
    method: str,
    concurrency: int,
    duration_s: float,
) -> dict[str, Any]:
    latencies_ms: list[float] = []
    errors = 0
    total = 0
    stop_at = time.perf_counter() + duration_s

    rss_start, cpu_start = _server_rusage(base_url)
    peak_rss = rss_start
    wall_start = time.perf_counter()

    limits = httpx.Limits(max_connections=concurrency + 10, max_keepalive_connections=concurrency + 5)
    async with httpx.AsyncClient(base_url=base_url, timeout=10.0, limits=limits) as client:
        async def _worker(worker_id: int) -> None:
            nonlocal errors, total
            i = 0
            while time.perf_counter() < stop_at:
                t0 = time.perf_counter()
                try:
                    if method == "GET":
                        resp = await client.get(endpoint)
                        ok = resp.status_code == 200
                    else:
                        resp = await client.post(
                            endpoint,
                            json={"query": f"3-day trip to City-{worker_id}-{i % 25}", "user_id": f"vu-{worker_id}"},
                        )
                        ok = resp.status_code == 202
                    elapsed = (time.perf_counter() - t0) * 1000.0
                    total += 1
                    if ok:
                        latencies_ms.append(elapsed)
                    else:
                        errors += 1
                except Exception:
                    total += 1
                    errors += 1
                i += 1

        async def _sampler() -> None:
            nonlocal peak_rss
            while time.perf_counter() < stop_at:
                try:
                    resp = await client.get("/__bench_rusage")
                    if resp.status_code == 200:
                        peak_rss = max(peak_rss, float(resp.json()["rss_mb"]))
                except Exception:
                    pass
                await asyncio.sleep(0.5)

        await asyncio.gather(*[_worker(w) for w in range(concurrency)], _sampler())

    wall_elapsed = time.perf_counter() - wall_start
    rss_end, cpu_end = _server_rusage(base_url)
    peak_rss = max(peak_rss, rss_end)
    cpu_pct = ((cpu_end - cpu_start) / wall_elapsed) * 100.0 if wall_elapsed > 0 else 0.0

    return {
        "endpoint": f"{method} {endpoint}",
        "mode": "sustained",
        "concurrency": concurrency,
        "duration_s": round(wall_elapsed, 2),
        "total_requests": total,
        "failed_requests": errors,
        "error_rate_pct": round((errors / total * 100.0) if total else 0.0, 3),
        "throughput_rps": round(total / wall_elapsed, 1),
        "p50_ms": round(_pct(latencies_ms, 50), 2),
        "p95_ms": round(_pct(latencies_ms, 95), 2),
        "p99_ms": round(_pct(latencies_ms, 99), 2),
        "mean_ms": round(statistics.mean(latencies_ms) if latencies_ms else 0.0, 2),
        "server_cpu_pct": round(cpu_pct, 1),
        "server_peak_rss_mb": round(peak_rss, 1),
    }


async def _run_short_burst(
    base_url: str,
    n_requests: int,
    concurrency: int,
) -> dict[str, Any]:
    latencies_ms: list[float] = []
    errors = 0
    sem = asyncio.Semaphore(concurrency)
    rss_start, cpu_start = _server_rusage(base_url)
    wall_start = time.perf_counter()

    async with httpx.AsyncClient(base_url=base_url, timeout=10.0) as client:
        async def _one(idx: int) -> None:
            nonlocal errors
            async with sem:
                t0 = time.perf_counter()
                try:
                    r = await client.post(
                        "/api/v1/trips",
                        json={"query": f"Weekend trip to BurstCity-{idx % 10}", "user_id": "burst-vu"},
                    )
                    if r.status_code == 202:
                        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                    else:
                        errors += 1
                except Exception:
                    errors += 1

        await asyncio.gather(*[_one(i) for i in range(n_requests)])

    wall_elapsed = time.perf_counter() - wall_start
    rss_end, cpu_end = _server_rusage(base_url)
    cpu_pct = ((cpu_end - cpu_start) / wall_elapsed) * 100.0 if wall_elapsed > 0 else 0.0
    return {
        "endpoint": "POST /api/v1/trips",
        "mode": f"short_burst (n={n_requests})",
        "concurrency": concurrency,
        "duration_s": round(wall_elapsed, 3),
        "total_requests": n_requests,
        "failed_requests": errors,
        "error_rate_pct": round(errors / n_requests * 100.0, 3),
        "throughput_rps": round(n_requests / wall_elapsed, 1),
        "p50_ms": round(_pct(latencies_ms, 50), 2),
        "p95_ms": round(_pct(latencies_ms, 95), 2),
        "p99_ms": round(_pct(latencies_ms, 99), 2),
        "mean_ms": round(statistics.mean(latencies_ms) if latencies_ms else 0.0, 2),
        "server_cpu_pct": round(cpu_pct, 1),
        "server_peak_rss_mb": round(max(rss_start, rss_end), 1),
    }


def main() -> None:
    scenarios = [
        ("sustained", "/health", "GET", 10, 5.0),
        ("sustained", "/api/v1/trips", "POST", 1, 5.0),
        ("sustained", "/api/v1/trips", "POST", 10, 5.0),
        ("sustained", "/api/v1/trips", "POST", 25, 5.0),
        ("burst", "/api/v1/trips", "POST", 25, 100),
    ]
    results = []
    for kind, ep, method, vus, param in scenarios:
        with _isolated_uvicorn_server() as base_url:
            if kind == "sustained":
                results.append(asyncio.run(_run_sustained_load(base_url, ep, method, concurrency=vus, duration_s=float(param))))
            else:
                results.append(asyncio.run(_run_short_burst(base_url, n_requests=int(param), concurrency=vus)))

    print("=" * 145)
    print("PILLAR 1: SUSTAINED vs BURST HTTP LOAD BENCHMARK (Isolated Real Uvicorn TCP Server + SQLite WAL + Async Queue)")
    print("=" * 145)
    for r in results:
        print(
            f"{r['endpoint']:<22} | {r['mode']:<20} | VUs={r['concurrency']:>2} | dur={r['duration_s']:>5.2f}s | "
            f"reqs={r['total_requests']:>5} | err={r['error_rate_pct']:>5.2f}% | RPS={r['throughput_rps']:>6.1f} | "
            f"p50={r['p50_ms']:>6.2f}ms | p95={r['p95_ms']:>6.2f}ms | p99={r['p99_ms']:>7.2f}ms | "
            f"CPU={r['server_cpu_pct']:>5.1f}% | RSS={r['server_peak_rss_mb']:>5.1f}MB"
        )
    print("=" * 145)
    out_file = Path(__file__).resolve().parent / "results_pillar1.json"
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
