from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections import defaultdict, deque
from typing import Any, AsyncIterator, Awaitable, Callable

from backend.core.config import get_settings
from backend.core.logging import get_logger
from backend.core.metrics import metrics

logger = get_logger(__name__)


class CacheService:
    """
    Unified Redis + In-Memory fallback service providing:
      - L1/L2 JSON key-value cache with TTL
      - Singleflight request coalescing (prevents cache stampedes)
      - Idempotency key locking (`claim_idempotency_key`)
      - Sliding-window rate limiting (`check_rate_limit`)
      - Pub/Sub channel fan-out for real-time SSE progress & notifications
    """

    def __init__(self, redis_url: str = "") -> None:
        self._redis_url = redis_url
        self._redis = None
        self._mem_store: dict[str, tuple[float, str]] = {}
        self._rate_buckets: dict[str, deque[float]] = defaultdict(deque)
        self._subscribers: dict[str, list[asyncio.Queue[str]]] = defaultdict(list)
        self._inflight: dict[str, asyncio.Future[Any]] = {}

        if redis_url:
            try:
                import redis.asyncio as aioredis  # type: ignore

                self._redis = aioredis.from_url(redis_url, decode_responses=True)
                logger.info("Connected CacheService to Redis")
            except Exception as exc:
                logger.warning(f"Redis unavailable ({exc}); falling back to in-memory cache")
                self._redis = None

    @staticmethod
    def canonical_key(prefix: str, *parts: Any) -> str:
        raw = "|".join(str(p).strip().lower() for p in parts)
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
        return f"tme:{prefix}:{digest}"

    async def get_json(self, key: str) -> Any | None:
        if self._redis is not None:
            raw = await self._redis.get(key)
        else:
            entry = self._mem_store.get(key)
            if entry is None:
                raw = None
            elif entry[0] < time.time():
                self._mem_store.pop(key, None)
                raw = None
            else:
                raw = entry[1]

        if raw is None:
            metrics.inc("tme_cache_requests_total", result="miss")
            return None

        metrics.inc("tme_cache_requests_total", result="hit")
        return json.loads(raw)

    async def set_json(self, key: str, value: Any, ttl_seconds: int) -> None:
        raw = json.dumps(value, default=str)
        if self._redis is not None:
            await self._redis.set(key, raw, ex=ttl_seconds)
        else:
            self._mem_store[key] = (time.time() + ttl_seconds, raw)

    async def get_or_compute(
        self,
        key: str,
        ttl_seconds: int,
        compute_fn: Callable[[], Awaitable[Any]],
        force_refresh: bool = False,
    ) -> tuple[Any, bool]:
        """Singleflight-protected cache lookup. Returns (value, cache_hit)."""
        if not force_refresh:
            cached = await self.get_json(key)
            if cached is not None:
                return cached, True

        if key in self._inflight:
            value = await self._inflight[key]
            return value, True

        loop = asyncio.get_running_loop()
        future: asyncio.Future[Any] = loop.create_future()
        self._inflight[key] = future
        try:
            value = await compute_fn()
            await self.set_json(key, value, ttl_seconds)
            if not future.done():
                future.set_result(value)
            return value, False
        except Exception as exc:
            if not future.done():
                future.set_exception(exc)
            raise
        finally:
            self._inflight.pop(key, None)

    async def claim_idempotency_key(self, key: str, ttl_seconds: int = 86400) -> bool:
        """
        Atomically claim an event_id for idempotent processing.
        Returns True if newly claimed, False if already processed.
        """
        full_key = f"tme:idem:{key}"
        if self._redis is not None:
            result = await self._redis.set(full_key, "1", nx=True, ex=ttl_seconds)
            return bool(result)

        now = time.time()
        existing = self._mem_store.get(full_key)
        if existing and existing[0] > now:
            return False
        self._mem_store[full_key] = (now + ttl_seconds, "1")
        return True

    async def check_rate_limit(
        self, client_key: str, limit: int, window_seconds: int = 60
    ) -> tuple[bool, int, int]:
        """
        Sliding-window rate limiter.
        Returns (allowed, remaining, retry_after_seconds).
        """
        now = time.time()
        window_start = now - window_seconds

        if self._redis is not None:
            rkey = f"tme:rl:{client_key}"
            pipe = self._redis.pipeline()
            pipe.zremrangebyscore(rkey, 0, window_start)
            pipe.zcard(rkey)
            pipe.zadd(rkey, {f"{now}:{id(pipe)}": now})
            pipe.expire(rkey, window_seconds)
            _, count, _, _ = await pipe.execute()
            if count >= limit:
                metrics.inc("tme_rate_limited_total", client="ip")
                return False, 0, window_seconds
            return True, max(0, limit - count - 1), 0

        bucket = self._rate_buckets[client_key]
        while bucket and bucket[0] < window_start:
            bucket.popleft()
        if len(bucket) >= limit:
            retry_after = max(1, int(window_seconds - (now - bucket[0])))
            metrics.inc("tme_rate_limited_total", client="ip")
            return False, 0, retry_after
        bucket.append(now)
        return True, max(0, limit - len(bucket)), 0

    async def publish(self, channel: str, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, default=str)
        if self._redis is not None:
            await self._redis.publish(channel, raw)
        else:
            for queue in list(self._subscribers.get(channel, [])):
                await queue.put(raw)

    async def subscribe(self, channel: str) -> AsyncIterator[dict[str, Any]]:
        if self._redis is not None:
            pubsub = self._redis.pubsub()
            await pubsub.subscribe(channel)
            try:
                async for message in pubsub.listen():
                    if message.get("type") == "message":
                        yield json.loads(message["data"])
            finally:
                await pubsub.unsubscribe(channel)
                await pubsub.close()
        else:
            queue: asyncio.Queue[str] = asyncio.Queue()
            self._subscribers[channel].append(queue)
            try:
                while True:
                    raw = await queue.get()
                    yield json.loads(raw)
            finally:
                if queue in self._subscribers.get(channel, []):
                    self._subscribers[channel].remove(queue)

    async def close(self) -> None:
        if self._redis is not None:
            await self._redis.close()


_cache_instance: CacheService | None = None


def get_cache() -> CacheService:
    global _cache_instance
    if _cache_instance is None:
        _cache_instance = CacheService(get_settings().redis_url)
    return _cache_instance


def reset_cache() -> None:
    global _cache_instance
    _cache_instance = None
