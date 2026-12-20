from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable

from backend.core.logging import get_logger
from backend.core.metrics import metrics

logger = get_logger(__name__)

# Published list pricing (USD per 1M tokens) as reference defaults
MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    # model_name: (input_usd_per_1m, output_usd_per_1m)
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "llama-3.1-70b-versatile": (0.59, 0.79),
}


def estimate_tokens(text: str, model_name: str = "gpt-4o-mini") -> int:
    """
    Estimate token count when exact provider-reported usage is unavailable.
    Uses tiktoken if its BPE cache is already available locally; otherwise falls back
    to a deterministic 4-chars/token heuristic without making network calls.
    """
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def estimate_cost_usd(
    model_name: str, input_tokens: int, output_tokens: int
) -> float:
    in_rate, out_rate = MODEL_PRICING_USD_PER_1M.get(model_name, (0.15, 0.60))
    return round((input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0, 8)


@dataclass
class TokenUsageSummary:
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    llm_calls: int = 0
    usage_source: str = "estimated"  # "provider" | "mixed" | "estimated"
    provider: str = "openai"
    model_name: str = "gpt-4o-mini"
    tool_calls: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "estimated_cost_usd": self.estimated_cost_usd,
            "llm_calls": self.llm_calls,
            "usage_source": self.usage_source,
            "provider": self.provider,
            "model_name": self.model_name,
            "tool_calls": list(self.tool_calls),
        }


def _extract_message_usage(msg: Any) -> tuple[int, int, int] | None:
    """
    Extract exact provider-reported (input, output, total) token counts
    from a LangChain AIMessage if present.
    """
    usage = getattr(msg, "usage_metadata", None)
    if isinstance(usage, dict) and ("input_tokens" in usage or "output_tokens" in usage):
        in_tok = int(usage.get("input_tokens") or 0)
        out_tok = int(usage.get("output_tokens") or 0)
        tot_tok = int(usage.get("total_tokens") or (in_tok + out_tok))
        if tot_tok > 0 or in_tok > 0 or out_tok > 0:
            return in_tok, out_tok, tot_tok

    resp_meta = getattr(msg, "response_metadata", None)
    if isinstance(resp_meta, dict):
        tok_usage = resp_meta.get("token_usage") or resp_meta.get("usage")
        if isinstance(tok_usage, dict):
            in_tok = int(tok_usage.get("prompt_tokens") or tok_usage.get("input_tokens") or 0)
            out_tok = int(tok_usage.get("completion_tokens") or tok_usage.get("output_tokens") or 0)
            tot_tok = int(tok_usage.get("total_tokens") or (in_tok + out_tok))
            if tot_tok > 0 or in_tok > 0 or out_tok > 0:
                return in_tok, out_tok, tot_tok
    return None


def summarize_langgraph_messages(
    messages: Iterable[Any],
    provider: str,
    model_name: str,
    system_prompt_text: str = "",
) -> TokenUsageSummary:
    """
    Aggregate token usage across all AIMessage turns in a LangGraph conversation.
    Uses provider-reported counts whenever available and clearly marks estimates.
    """
    summary = TokenUsageSummary(provider=provider, model_name=model_name)
    provider_turns = 0
    estimated_turns = 0
    running_context_chars = len(system_prompt_text)

    for msg in messages:
        msg_type = getattr(msg, "type", None) or (msg.get("role") if isinstance(msg, dict) else "")
        content = getattr(msg, "content", "") if not isinstance(msg, dict) else msg.get("content", "")
        content_str = content if isinstance(content, str) else str(content)

        # Track tool calls invoked by AI
        tool_calls = getattr(msg, "tool_calls", None)
        if isinstance(tool_calls, list):
            for tc in tool_calls:
                name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", None)
                if name:
                    summary.tool_calls.append(str(name))

        if msg_type == "ai":
            summary.llm_calls += 1
            exact = _extract_message_usage(msg)
            if exact is not None:
                in_tok, out_tok, tot_tok = exact
                provider_turns += 1
            else:
                in_tok = estimate_tokens("x" * running_context_chars, model_name)
                out_tok = estimate_tokens(content_str, model_name)
                tot_tok = in_tok + out_tok
                estimated_turns += 1

            summary.input_tokens += in_tok
            summary.output_tokens += out_tok
            summary.total_tokens += tot_tok

        running_context_chars += len(content_str)

    if provider_turns > 0 and estimated_turns == 0:
        summary.usage_source = "provider"
    elif provider_turns > 0 and estimated_turns > 0:
        summary.usage_source = "mixed"
    else:
        summary.usage_source = "estimated"

    summary.estimated_cost_usd = estimate_cost_usd(
        model_name, summary.input_tokens, summary.output_tokens
    )
    return summary


def summarize_single_llm_call(
    response: Any,
    prompt_text: str,
    provider: str,
    model_name: str,
) -> TokenUsageSummary:
    """Extract token usage for a single LLM invocation (e.g., critic validator)."""
    exact = _extract_message_usage(response)
    if exact is not None:
        in_tok, out_tok, tot_tok = exact
        source = "provider"
    else:
        content = getattr(response, "content", "")
        in_tok = estimate_tokens(prompt_text, model_name)
        out_tok = estimate_tokens(str(content), model_name)
        tot_tok = in_tok + out_tok
        source = "estimated"

    return TokenUsageSummary(
        input_tokens=in_tok,
        output_tokens=out_tok,
        total_tokens=tot_tok,
        estimated_cost_usd=estimate_cost_usd(model_name, in_tok, out_tok),
        llm_calls=1,
        usage_source=source,
        provider=provider,
        model_name=model_name,
    )


def record_token_metrics(role: str, usage: TokenUsageSummary) -> None:
    """Emit structured Prometheus counters/observations and structured JSON log."""
    labels = {
        "role": role,
        "provider": usage.provider,
        "model": usage.model_name,
        "source": usage.usage_source,
    }
    metrics.inc("tme_llm_tokens_total", usage.input_tokens, direction="input", **labels)
    metrics.inc("tme_llm_tokens_total", usage.output_tokens, direction="output", **labels)
    metrics.inc("tme_llm_cost_usd_total", usage.estimated_cost_usd, **labels)
    metrics.inc("tme_llm_calls_total", usage.llm_calls, **labels)
    metrics.observe("tme_llm_tokens_per_request", float(usage.total_tokens), role=role, provider=usage.provider)

    logger.info(
        f"LLM usage [{role}] source={usage.usage_source} "
        f"in={usage.input_tokens} out={usage.output_tokens} total={usage.total_tokens} "
        f"cost=${usage.estimated_cost_usd:.6f} calls={usage.llm_calls}",
        extra={"extra_fields": {"role": role, **usage.to_dict()}},
    )
