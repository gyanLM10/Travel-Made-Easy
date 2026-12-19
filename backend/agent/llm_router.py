from __future__ import annotations

import asyncio
import time
from typing import Any, Callable

from backend.core.config import get_settings
from backend.core.logging import get_logger
from backend.core.metrics import metrics
from backend.core.resilience import CircuitBreaker

logger = get_logger(__name__)


class LLMRouter:
    """
    Singleton-friendly agent runner with:
      - Compiled LangGraph caching per provider (no per-request rebuild)
      - Automatic primary -> fallback provider failover (OpenAI -> Groq)
      - Circuit breaker protection per provider
    """

    def __init__(self) -> None:
        self._graphs: dict[str, Any] = {}
        self._breakers: dict[str, CircuitBreaker] = {
            "openai": CircuitBreaker("llm_openai", failure_threshold=3, recovery_timeout_seconds=60),
            "groq": CircuitBreaker("llm_groq", failure_threshold=3, recovery_timeout_seconds=60),
        }

    def _get_graph(self, provider: str):
        if provider not in self._graphs:
            from Agent.agentic_workflow import GraphBuilder

            builder = GraphBuilder(model_provider=provider)
            self._graphs[provider] = builder()
        return self._graphs[provider]

    def run_plan_sync(
        self,
        question: str,
        progress_cb: Callable[[str, str], None] | None = None,
    ) -> dict[str, Any]:
        settings = get_settings()
        providers = [settings.primary_llm_provider]
        if settings.fallback_llm_provider and settings.fallback_llm_provider != settings.primary_llm_provider:
            providers.append(settings.fallback_llm_provider)

        last_exc: Exception | None = None
        started = time.perf_counter()

        for idx, provider in enumerate(providers):
            breaker = self._breakers.get(provider)
            try:
                if progress_cb:
                    progress_cb("planning", f"Generating itinerary via {provider}...")

                def _invoke() -> str:
                    graph = self._get_graph(provider)
                    output = graph.invoke(
                        {"messages": [{"role": "user", "content": question}]},
                        config={"recursion_limit": settings.agent_recursion_limit},
                    )
                    if isinstance(output, dict) and "messages" in output:
                        last_msg = output["messages"][-1]
                        return last_msg.content if hasattr(last_msg, "content") else str(last_msg)
                    return str(output)

                plan = breaker.call(_invoke) if breaker else _invoke()

                if progress_cb:
                    progress_cb("validating", "Running critic trustworthiness validation...")

                from utils.response_validator import validate

                validation = validate(question=question, plan=plan)
                latency_ms = round((time.perf_counter() - started) * 1000, 2)
                metrics.inc("tme_plans_generated_total", provider=provider, status="success")
                metrics.observe("tme_plan_latency_seconds", latency_ms / 1000.0, provider=provider)
                if idx > 0:
                    metrics.inc("tme_llm_failovers_total", to_provider=provider)

                return {
                    "plan": plan,
                    "validation": validation,
                    "provider_used": provider,
                    "latency_ms": latency_ms,
                }
            except Exception as exc:
                last_exc = exc
                logger.warning(f"LLM provider '{provider}' failed: {exc}")
                metrics.inc("tme_plans_generated_total", provider=provider, status="error")

        raise RuntimeError(f"All LLM providers failed. Last error: {last_exc}")

    async def run_plan(
        self,
        question: str,
        progress_cb: Callable[[str, str], None] | None = None,
    ) -> dict[str, Any]:
        return await asyncio.to_thread(self.run_plan_sync, question, progress_cb)


_router: LLMRouter | None = None


def get_llm_router() -> LLMRouter:
    global _router
    if _router is None:
        _router = LLMRouter()
    return _router
