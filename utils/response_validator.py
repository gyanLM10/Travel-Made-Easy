"""
Response Validator — Hallucination Control Layer
------------------------------------------------
Runs a deterministic critic LLM (`gpt-4o-mini`, temperature=0) on every
generated travel plan and returns a structured trustworthiness assessment:
  - confidence_score (0-100)
  - trustworthy flag
  - uncertain_claims  (prices, hours, visa policies, etc.)
  - verified_by_tools (tools that grounded the answer)
  - summary           (one-line verdict)

Extracts provider-reported token usage (or clearly tagged estimates) and
records Prometheus metrics. Falls back gracefully if the critic call fails.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, TypedDict


class ValidationResult(TypedDict, total=False):
    confidence_score: int          # 0-100
    trustworthy: bool              # True if score >= 60
    uncertain_claims: list[str]    # specific things to double-check
    verified_by_tools: list[str]   # tools that grounded the answer
    summary: str                   # one-sentence verdict
    _token_usage: dict[str, Any]   # internal usage metadata for router aggregation


_CRITIC_PROMPT = """\
Strict travel fact-checker. Flag unverifiable/volatile specifics stated as exact facts (ticket prices, visa fees, opening hours, transit times). Penalize exact unsourced figures; reward ranges marked as estimates.

QUERY: {question}
TOOLS_CALLED: {tools_used}
PLAN:
{plan}

Return JSON only:
{{"confidence_score":<0-100>,"trustworthy":<score>=60>,"uncertain_claims":[<short strings>],"verified_by_tools":[<grounded topics>],"summary":"<1 sentence>"}}
Bands: 80-100 mostly estimates/grounded; 50-79 verify before booking; 0-49 many unsourced specifics."""


def validate(
    question: str,
    plan: str,
    tools_used: list[str] | None = None,
) -> ValidationResult:
    """
    Run the critic LLM on the generated travel plan.
    Never raises — returns a safe default on any failure.
    """
    try:
        return _run_critic(question, plan, tools_used=tools_used)
    except Exception as exc:
        print(f"⚠️ ResponseValidator failed (non-critical): {exc}")
        return _safe_default()


def _run_critic(
    question: str,
    plan: str,
    tools_used: list[str] | None = None,
) -> ValidationResult:
    from langchain_openai import ChatOpenAI

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return _safe_default()

    model_name = "gpt-4o-mini"
    critic_llm = ChatOpenAI(
        model=model_name,
        temperature=0,
        max_tokens=384,
        timeout=30,
        model_kwargs={"response_format": {"type": "json_object"}},
    )

    tools_str = ", ".join(sorted(set(tools_used))) if tools_used else "unknown"
    prompt = _CRITIC_PROMPT.format(
        question=question[:300],
        tools_used=tools_str,
        plan=plan[:2400],
    )
    response = critic_llm.invoke(prompt)

    token_usage_dict: dict[str, Any] | None = None
    try:
        from backend.core.token_tracker import record_token_metrics, summarize_single_llm_call

        usage = summarize_single_llm_call(
            response=response,
            prompt_text=prompt,
            provider="openai",
            model_name=model_name,
        )
        record_token_metrics("critic", usage)
        token_usage_dict = usage.to_dict()
    except Exception:
        pass

    raw = response.content.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)

    data = json.loads(raw)

    result: ValidationResult = {
        "confidence_score": int(data.get("confidence_score", 50)),
        "trustworthy": bool(data.get("trustworthy", True)),
        "uncertain_claims": list(data.get("uncertain_claims", [])),
        "verified_by_tools": list(data.get("verified_by_tools", [])),
        "summary": str(data.get("summary", "")),
    }
    if token_usage_dict is not None:
        result["_token_usage"] = token_usage_dict
    return result


def _safe_default() -> ValidationResult:
    """Returned when the critic call cannot complete."""
    return ValidationResult(
        confidence_score=-1,
        trustworthy=True,
        uncertain_claims=[],
        verified_by_tools=[],
        summary="Trustworthiness check unavailable.",
    )
