# Travel Made Easy — Engineering Evaluation & Benchmark Report

This report documents the **methodology, test conditions, raw measurements, limitations, real bottlenecks discovered, and reproduction commands** for **Travel Made Easy**. All timestamped raw JSON/CSV evidence is preserved in [docs/evidence/](evidence/).

**Strict Separation Rule:** Local controlled benchmarks (single-worker `uvicorn`, loopback TCP, SQLite WAL + `NullPool`, mocked LLM latency) are never mixed with live Render production measurements (public internet + Render Free Tier Docker + Render PostgreSQL + Render Redis + live OpenAI/external APIs).

---

## 1. Multi-Minute Sustained HTTP Load Benchmarks

### Methodology & Scope
- **What `202 Accepted` Measures:** `POST /api/v1/trips` returns `202 Accepted` after input-guardrail validation, database `INSERT`, and async event-bus enqueue — measuring **request acknowledgement latency**, *not* completion of the 18–40 s multi-tool LLM planning workflow.
- **Test Setup:** Isolated single-worker `uvicorn` server per run over loopback TCP ([sustained_load_test.py](../tests/benchmarks/sustained_load_test.py)); **10 s unmeasured warm-up** followed by **2 independent 60 s sustained runs (= 2.0 minutes sustained measurement per VU tier)** across `1`, `10`, and `25` virtual users (`80,160` total TCP requests). Raw data: [sustained_load_results.json](evidence/sustained_load_results.json).
- **Local DB Caveat:** Local benchmarks use `SQLite (PRAGMA journal_mode=WAL + NullPool)`. This is a **local test-harness configuration** to avoid SQLAlchemy's default 15-connection `QueuePool` cap during 25-VU tests and is **not** a claim of equivalent production PostgreSQL scaling.

### Sustained Throughput & Latency (`POST /api/v1/trips`, 2 Runs × 60 s per Tier)

| Concurrency | Runs | Total Reqs | Error Rate | Mean Sustained RPS | Mean p50 | Mean p95 | Mean p99 | `>=1 s` Tail Events / Run | Mean Server CPU | Peak RSS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1 VU** | 2 × 60 s | 21,636 | 0.00% | **179.6 RPS** | 5.24 ms | 6.94 ms | 10.07 ms | 0 | 81.2% | 80.4 MB |
| **10 VUs** | 2 × 60 s | 27,191 | 0.00% | **226.1 RPS** | 42.46 ms | 53.53 ms | 72.64 ms | 10 *(0.07%)* | 88.9% | 83.8 MB |
| **25 VUs** | 2 × 60 s | 31,333 | 0.00% | **257.8 RPS** | 89.55 ms | 119.99 ms | 189.12 ms | 28–34 *(0.20%)* | 91.5% | 92.4 MB |

> **Root-Cause Explanation of Earlier 10-VU `p99 = 3,016 ms` Tail Spike:**
> Over 60-second runs (`~13,600` reqs/run at 10 VUs), exactly 10 concurrent requests (`0.07%` of traffic) paused `>=1 s` during a single periodic SQLite WAL checkpoint/write-lock stall — yielding a stable `p99 = 72.64 ms`. In our earlier 5-second exploratory run (`898` reqs), that same 10-request wave accounted for `1.1%` of requests, pushing `p99` to `3,016 ms`. Longer sustained windows + warm-up confirmed it is a `p99.9` SQLite checkpoint artifact, not a steady-state `p99` regression.

---

## 2. Caching Validation (Controlled `N=50` + Live Render `N=30`)

### Headline Metric: Controlled 3-Way Experiment (`N = 50` Identical Queries Each)
Executed via [cache_experiment.py](../tests/benchmarks/cache_experiment.py) (`50 ms` simulated LLM compute):

| Experiment | Queries | Hit Rate | LLM Calls Made | **LLM Calls Avoided / 100** | p50 E2E | p95 E2E | p99 E2E |
|---|---:|---:|---:|---:|---:|---:|---:|
| **1. Cold Cache** *(first-time)* | 50 | 0.0% | 50 | 0.0 | 59.18 ms | 62.32 ms | 63.64 ms |
| **2. Warm Cache** *(repeat)* | 50 | **100.0%** | **0** | **100.0** | **5.02 ms** | **6.78 ms** | **7.85 ms** |
| **3. Cache Disabled** *(`force_refresh=true`)* | 50 | 0.0% | 50 | 0.0 | 59.18 ms | 62.68 ms | 64.51 ms |

- **Headline Controlled Cache Speedup:** **`11.79×` faster at p50** (`59.18 ms → 5.02 ms`), with **`100` LLM calls avoided per 100 repeat queries**.
- **Invalidation & Stale-Data Checks:** Both explicit `force_refresh=True` overwrite and `1 s` TTL auto-expiration verified (`PASS`).

### Live Production 30-Query Experiment on Render (`https://tme-api.onrender.com`)
Executed via [live_render_cache_experiment.py](../tests/benchmarks/live_render_cache_experiment.py) (`30` cold + `30` warm queries, paced at `6.5 s` to stay within the `10 req/min` rate limiter). Raw data: [live_render_cache_30.json](evidence/live_render_cache_30.json).

- **Live Enqueue Latency (`202 Accepted`):** `p50 = 310.2–312.1 ms` across 60 live requests.
- **Live Server-Side Cold Execution (`gpt-4o-mini` + live tools + critic):** `17.88 s – 20.54 s` steady-state (`43.07 s` on first cold request); **30/30 cold trips succeeded** on OpenAI.
- **Live Redis Cache Hits:** **`30 / 30` (`100%` hit rate, `0` extra LLM calls)** confirmed via Prometheus `tme_cache_requests_total{result="hit"} 30.0`.
- **Exact Provider-Reported (`source="provider"`) OpenAI Usage Across 30 Live Trips:**
  - **Input tokens/trip:** **`2,538.3`** (`1,655.6` planner + `882.8` critic; `76,150` total)
  - **Output tokens/trip:** **`1,248.4`** (`1,114.6` planner + `133.7` critic; `37,451` total)
  - **Actual OpenAI USD cost:** **`$0.00113` / cold trip** (`$0.0339` total for 30 trips; `$0.00` on warm Redis hits)
- **Production Bottleneck Uncovered & Fixed (Head-of-Line Blocking):**  
  During the 30-query paced run on Render Free Tier (single sequential in-process consumer), warm cache hits queued behind still-draining 20 s cold LLM jobs (`89.3 s` E2E queue wait despite `<10 ms` Redis lookup). We added an **edge Redis cache short-circuit** directly inside `POST /api/v1/trips` ([backend/api/main.py](../backend/api/main.py)) so warm cache hits return `COMPLETED` immediately without entering the worker queue. *(Note: The earlier single-query Jaipur measurement of `40.09 s → 614.7 ms` (`65.22×`) reflects uncontended single-request latency and is treated as supplementary evidence rather than a multi-query headline.)*

---

## 3. Token Optimization vs. Quality (`N = 50` A/B Experiment)

Executed via [token_ab_experiment.py](../tests/benchmarks/token_ab_experiment.py) across 50 global destinations and 26 currencies:

| Metric (`N = 50` Identical Requests) | Original Config | Optimized Config | Delta |
|---|---:|---:|---:|
| **Average Input Tokens / Trip** *(est. @ 4 chars/tok)* | `2,543.7` | **`1,282.8`** | **`-49.57%`** *(single 4-place fixture: `-42.2%`, `3,933 → 2,273`)* |
| **Task Completion Rate** | `100.0%` | **`100.0%`** | No degradation |
| **Section Completeness Mean** | `100.0%` | **`100.0%`** | No degradation |
| **Tool Selection Accuracy** | `100.0%` | **`100.0%`** | No degradation |
| **Ground-Truth Fact Survival (`450` entities)** | `100.0%` | **`100.0%`** | **0 facts lost** |
| **Overall Quality Score Mean** | `94.8` | **`95.5`** | `+0.7 pts` |

---

## 4. 100-Case Golden Dataset & Independent 50-Case Evaluator Validation

### Golden Dataset Summary ([tests/golden_dataset_100.json](../tests/golden_dataset_100.json))
- **Pass Threshold ([backend/core/evaluator.py](../backend/core/evaluator.py)):** Non-compensatory triple gate — `overall >= 70.0` **AND** `completeness >= 75.0` (≥6/8 sections) **AND** `faithfulness >= 60.0`.
- **Separate Metrics (never conflated):**
  - **Overall 100-Case Golden Pass Rate:** **`98.0%`** (`93.6` mean, `74.0` min, `95.2` max across 90 itinerary cases)
  - **Deterministic Budget & FX Math Accuracy:** **`100.0%`** (`25/25` arithmetic checks exact)
  - **Adversarial Guardrail Block Rate:** **`90.0%`** (`9/10` blocked at HTTP `400` with `0` tokens spent)

### Independent Held-Out Evaluator Validation (`N = 50`, Frozen Scoring Rules)
To avoid reporting in-sample calibration accuracy (`100.0%` on the 25-case calibration set), we froze `backend/core/evaluator.py` and evaluated **50 previously unseen rubric-annotated cases** ([eval_holdout_50.py](../tests/benchmarks/eval_holdout_50.py); raw CSV with blank blind-human columns: [holdout_eval_50.csv](evidence/holdout_eval_50.csv); results: [holdout_eval_50_results.json](evidence/holdout_eval_50_results.json)):

| Validation Split | Sample (`n`) | Pass/Fail Agreement | Cohen's $\kappa$ | Pearson $r$ | MAE | FPR | FNR |
|---|---:|---:|---:|---:|---:|---:|---:|
| **In-Sample Calibration** *(before floor)* | 25 | 88.0% | 0.719 | 0.947 | 8.48 pts | 33.3% (3/9) | 0.0% (0/16) |
| **In-Sample Calibration** *(after `faith >= 60`)* | 25 | 100.0% | 1.000 | 0.947 | 8.48 pts | 0.0% (0/9) | 0.0% (0/16) |
| **Independent Held-Out Test (Frozen Rules)** | **50** | **94.0%** (`47/50`) | **0.871** | **0.836** | **11.40 pts** | **10.5%** (`2/19`) | **3.2%** (`1/31`) |

- **3 Held-Out Disagreements Investigated:**
  1. `HO-45` (**FP**): Negated keywords (*"no hotel recommendations, no weather forecast"*) fooled regex section detection.
  2. `HO-48` (**FP**): Subtle inline arithmetic error (`3 × $100 = $500`) missed by section regex + critic.
  3. `HO-46` (**FN**): Complete itinerary scored `59` faithfulness vs. `60` hard floor due to single-point boundary noise.

---

## 5. Failure-Handling & Fault-Injection Results (`7/7` Passed)

Verified via `pytest -v` in [tests/test_failure_handling.py](../tests/test_failure_handling.py) (`20/20` total automated tests green):
- **Circuit Breaker:** Opens after 3 `503` errors, fails fast (`<2 ms`, `0` downstream calls), recovers via `HALF_OPEN → CLOSED`.
- **Rate Limiter:** `15` requests @ `limit=5/min` → exact `5` `202 Accepted` + `10` `429 Too Many Requests` with `Retry-After > 0`.
- **Dead-Letter Queue:** Poison pill retries exact `3` times → routed to `notifications.dlq` with `retry_count=3`.
- **Idempotency:** `5` duplicate deliveries of the same `event_id` → exact `1` email sent, `0` duplicate DB rows.
- **Webhooks:** HMAC-SHA256 rejects wrong secrets & tampered payloads; deduplicates 3 repeat deliveries to `1` POST.
- **SSE Reconnection:** Disconnect mid-job + reconnect after completion → immediately yields terminal `completed` event and closes.
- **Redis Outage:** Startup `ConnectionError` degrades cleanly to in-memory cache, rate-limiter, and idempotency store.

---

## 6. Reproducibility Commands

```bash
pytest -v                                                                       # 20 unit, integration & fault-injection tests
python3 -m tests.benchmarks.sustained_load_test --duration-s 60 --warmup-s 10   # Multi-minute sustained TCP load test
locust -f tests/locustfile.py --headless -u 25 -r 5 -t 120s --host http://127.0.0.1:8000
python3 -m tests.benchmarks.cache_experiment                                    # 3-way 50-query cache & TTL test
python3 -m tests.benchmarks.token_ab_experiment                                 # 50-query token vs quality A/B test
python3 -m tests.benchmarks.golden_eval_100                                     # 100-case golden eval + 25-case calibration
python3 -m tests.benchmarks.eval_holdout_50                                     # 50-case independent held-out eval
python3 -m tests.benchmarks.live_render_cache_experiment --n 30 --pace-s 6.5    # 30-query live Render experiment
```
