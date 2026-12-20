from __future__ import annotations

import asyncio
import time
from typing import Any, Callable

from backend.core.config import get_settings
from backend.core.evaluator import evaluate_itinerary, record_evaluation_metrics
from backend.core.logging import get_logger
from backend.core.metrics import metrics
from backend.core.resilience import CircuitBreaker
from backend.core.token_tracker import (
    TokenUsageSummary,
    estimate_cost_usd,
    record_token_metrics,
    summarize_langgraph_messages,
)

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
            model_name = settings.openai_model if provider == "openai" else settings.groq_model
            try:
                if progress_cb:
                    progress_cb("planning", f"Generating itinerary via {provider}...")

                def _invoke() -> tuple[str, list[Any]]:
                    graph = self._get_graph(provider)
                    output = graph.invoke(
                        {"messages": [{"role": "user", "content": question}]},
                        config={"recursion_limit": settings.agent_recursion_limit},
                    )
                    if isinstance(output, dict) and "messages" in output:
                        msgs = output["messages"]
                        last_msg = msgs[-1]
                        text = last_msg.content if hasattr(last_msg, "content") else str(last_msg)
                        return text, msgs
                    return str(output), []

                plan, msgs = breaker.call(_invoke) if breaker else _invoke()

                from prompt_library.prompt import SYSTEM_PROMPT

                planner_usage = summarize_langgraph_messages(
                    msgs,
                    provider=provider,
                    model_name=model_name,
                    system_prompt_text=str(SYSTEM_PROMPT.content),
                )
                record_token_metrics("planner", planner_usage)

                if progress_cb:
                    progress_cb("validating", "Running critic trustworthiness validation...")

                from utils.response_validator import validate

                validation = validate(
                    question=question,
                    plan=plan,
                    tools_used=planner_usage.tool_calls,
                )
                critic_usage_dict = validation.pop("_token_usage", None)
                critic_in = int(critic_usage_dict.get("input_tokens", 0)) if isinstance(critic_usage_dict, dict) else 0
                critic_out = int(critic_usage_dict.get("output_tokens", 0)) if isinstance(critic_usage_dict, dict) else 0
                critic_src = critic_usage_dict.get("usage_source", "estimated") if isinstance(critic_usage_dict, dict) else "estimated"

                total_in = planner_usage.input_tokens + critic_in
                total_out = planner_usage.output_tokens + critic_out
                combined_source = (
                    "provider"
                    if planner_usage.usage_source == "provider" and critic_src == "provider"
                    else ("mixed" if "provider" in (planner_usage.usage_source, critic_src) else "estimated")
                )
                combined_usage = TokenUsageSummary(
                    input_tokens=total_in,
                    output_tokens=total_out,
                    total_tokens=total_in + total_out,
                    estimated_cost_usd=round(
                        planner_usage.estimated_cost_usd
                        + estimate_cost_usd(settings.critic_model, critic_in, critic_out),
                        8,
                    ),
                    llm_calls=planner_usage.llm_calls + (1 if critic_usage_dict else 0),
                    usage_source=combined_source,
                    provider=provider,
                    model_name=model_name,
                    tool_calls=planner_usage.tool_calls,
                )

                latency_ms = round((time.perf_counter() - started) * 1000, 2)
                eval_report = evaluate_itinerary(
                    query=question,
                    plan=plan,
                    validation=validation,
                    tools_used=planner_usage.tool_calls,
                    total_tokens=combined_usage.total_tokens,
                    latency_ms=latency_ms,
                )
                record_evaluation_metrics(eval_report, provider=provider)
                validation["evaluation"] = eval_report.to_dict()

                metrics.inc("tme_plans_generated_total", provider=provider, status="success")
                metrics.observe("tme_plan_latency_seconds", latency_ms / 1000.0, provider=provider)
                if idx > 0:
                    metrics.inc("tme_llm_failovers_total", to_provider=provider)

                return {
                    "plan": plan,
                    "validation": validation,
                    "evaluation": eval_report.to_dict(),
                    "provider_used": provider,
                    "latency_ms": latency_ms,
                    "token_usage": combined_usage.to_dict(),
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
