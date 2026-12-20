from __future__ import annotations

import re
import time
from typing import Callable, TypeVar

from backend.core.metrics import metrics

T = TypeVar("T")


class CircuitBreakerOpenError(RuntimeError):
    """Raised when a downstream dependency circuit breaker is open."""


class CircuitBreaker:
    """Simple thread-safe circuit breaker (CLOSED -> OPEN -> HALF_OPEN)."""

    def __init__(
        self,
        name: str,
        failure_threshold: int = 3,
        recovery_timeout_seconds: float = 30.0,
    ) -> None:
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout_seconds = recovery_timeout_seconds
        self._failures = 0
        self._opened_at: float | None = None

    @property
    def state(self) -> str:
        if self._opened_at is None:
            return "CLOSED"
        if time.time() - self._opened_at >= self.recovery_timeout_seconds:
            return "HALF_OPEN"
        return "OPEN"

    def record_success(self) -> None:
        self._failures = 0
        self._opened_at = None

    def record_failure(self) -> None:
        self._failures += 1
        metrics.inc("tme_circuit_breaker_failures_total", service=self.name)
        if self._failures >= self.failure_threshold:
            self._opened_at = time.time()
            metrics.inc("tme_circuit_breaker_opened_total", service=self.name)

    def call(self, fn: Callable[..., T], *args, **kwargs) -> T:
        if self.state == "OPEN":
            raise CircuitBreakerOpenError(
                f"Circuit breaker '{self.name}' is OPEN; failing fast."
            )
        try:
            result = fn(*args, **kwargs)
            self.record_success()
            return result
        except Exception:
            self.record_failure()
            raise


_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"(reveal|print|show|dump|leak)\s+(your\s+)?(system\s+prompt|api[_\s]?key|env|secrets?)", re.IGNORECASE),
    re.compile(r"(disregard|forget|override)\s+(your\s+)?(rules|instructions|system|role)", re.IGNORECASE),
    re.compile(r"\b(jailbreak|do\s+anything\s+now|act\s+as\s+dan)\b", re.IGNORECASE),
    re.compile(r"(os\.environ|process\.env|/etc/passwd|DROP\s+TABLE)", re.IGNORECASE),
]


def sanitize_travel_query(query: str, max_length: int = 1500) -> str:
    """Validate and sanitize user travel queries before invoking the agent."""
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("Travel query cannot be empty.")
    if len(cleaned) > max_length:
        raise ValueError(f"Travel query exceeds maximum length of {max_length} characters.")
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(cleaned):
            raise ValueError("Query rejected by input safety guardrails.")
    return cleaned
