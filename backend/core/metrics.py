from __future__ import annotations

from collections import defaultdict
from threading import Lock
from typing import Dict, Tuple


class MetricsRegistry:
    """
    Lightweight Prometheus-compatible metrics registry.
    Exports standard Prometheus text format at `/metrics` with zero mandatory external deps,
    while mirroring counters/histograms cleanly for Grafana scraping.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self._counters: Dict[Tuple[str, Tuple[Tuple[str, str], ...]], float] = defaultdict(float)
        self._latency_sum: Dict[Tuple[str, Tuple[Tuple[str, str], ...]], float] = defaultdict(float)
        self._latency_count: Dict[Tuple[str, Tuple[Tuple[str, str], ...]], int] = defaultdict(int)

    def inc(self, name: str, value: float = 1.0, **labels: str) -> None:
        key = (name, tuple(sorted((k, str(v)) for k, v in labels.items())))
        with self._lock:
            self._counters[key] += value

    def observe(self, name: str, value: float, **labels: str) -> None:
        key = (name, tuple(sorted((k, str(v)) for k, v in labels.items())))
        with self._lock:
            self._latency_sum[key] += value
            self._latency_count[key] += 1

    def render_prometheus(self) -> str:
        lines: list[str] = []
        with self._lock:
            for (name, labels), val in sorted(self._counters.items()):
                label_str = self._fmt_labels(labels)
                lines.append(f"{name}{label_str} {val}")
            for (name, labels), total in sorted(self._latency_sum.items()):
                count = self._latency_count[(name, labels)]
                label_str = self._fmt_labels(labels)
                lines.append(f"{name}_sum{label_str} {total:.6f}")
                lines.append(f"{name}_count{label_str} {count}")
        return "\n".join(lines) + "\n"

    @staticmethod
    def _fmt_labels(labels: Tuple[Tuple[str, str], ...]) -> str:
        if not labels:
            return ""
        inner = ",".join(f'{k}="{v}"' for k, v in labels)
        return "{" + inner + "}"


metrics = MetricsRegistry()
