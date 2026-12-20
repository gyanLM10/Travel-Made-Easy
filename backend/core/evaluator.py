from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from backend.core.logging import get_logger
from backend.core.metrics import metrics

logger = get_logger(__name__)

# Required itinerary sections and their regex detectors
_REQUIRED_SECTIONS: dict[str, re.Pattern[str]] = {
    "dual_itinerary": re.compile(r"off[- ]?beat|hidden\s+gem|local\s+alternative", re.IGNORECASE),
    "day_by_day": re.compile(r"\bday\s*1\b", re.IGNORECASE),
    "hotels": re.compile(r"\bhotel|stay|accommodation|hostel|resort\b", re.IGNORECASE),
    "restaurants": re.compile(r"\brestaurant|dining|eat|cuisine|cafe|food\b", re.IGNORECASE),
    "attractions": re.compile(r"\battraction|sight|landmark|museum|temple|palace|tower\b", re.IGNORECASE),
    "transport": re.compile(r"\btransport|metro|train|bus|taxi|uber|walk|tram|ferry\b", re.IGNORECASE),
    "weather": re.compile(r"\bweather|temperature|forecast|°c|°f|rain|sunny|climate\b", re.IGNORECASE),
    "cost_breakdown": re.compile(r"\bbudget|cost|expense|total|per[- ]?day|daily\b", re.IGNORECASE),
}

# Expected tool categories inferred from the user query
_BUDGET_RE = re.compile(r"\bbudget|cost|price|cheap|luxury|expense|usd|eur|inr|jpy|gbp|currency\b", re.IGNORECASE)
_CURRENCY_RE = re.compile(r"\bconvert|currency|usd|eur|inr|jpy|gbp|exchange\b", re.IGNORECASE)

_TOOL_CATEGORY_MAP: dict[str, str] = {
    "get_current_weather": "weather",
    "get_weather_forecast": "weather",
    "search_attractions": "places",
    "search_restaurants": "places",
    "search_activities": "places",
    "search_transportation": "places",
    "estimate_total_hotel_cost": "budget",
    "calculate_total_expense": "budget",
    "calculate_daily_expense_budget": "budget",
    "convert_currency": "currency",
}


@dataclass
class EvaluationReport:
    completeness_score: float       # 0-100: required itinerary sections present
    tool_grounding_score: float     # 0-100: recall of expected live tool categories
    faithfulness_score: float       # 0-100: critic confidence adjusted for unverified claims
    efficiency_score: float         # 0-100: token & latency efficiency vs target budget
    overall_score: float            # 0-100: weighted composite quality score
    grade: str                      # A | B | C | D | F
    passed: bool                    # True if overall_score >= 70 and completeness >= 75
    missing_sections: list[str] = field(default_factory=list)
    expected_tool_categories: list[str] = field(default_factory=list)
    used_tool_categories: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "completeness_score": round(self.completeness_score, 1),
            "tool_grounding_score": round(self.tool_grounding_score, 1),
            "faithfulness_score": round(self.faithfulness_score, 1),
            "efficiency_score": round(self.efficiency_score, 1),
            "overall_score": round(self.overall_score, 1),
            "grade": self.grade,
            "passed": self.passed,
            "missing_sections": list(self.missing_sections),
            "expected_tool_categories": list(self.expected_tool_categories),
            "used_tool_categories": list(self.used_tool_categories),
        }


def _score_to_grade(score: float) -> str:
    if score >= 90:
        return "A"
    if score >= 80:
        return "B"
    if score >= 70:
        return "C"
    if score >= 60:
        return "D"
    return "F"


def infer_expected_tool_categories(query: str) -> list[str]:
    """Infer which live tool categories should be invoked for a given travel query."""
    expected = ["places", "weather"]
    if _BUDGET_RE.search(query):
        expected.append("budget")
    if _CURRENCY_RE.search(query):
        expected.append("currency")
    return expected


def evaluate_itinerary(
    query: str,
    plan: str,
    validation: dict[str, Any] | None = None,
    tools_used: list[str] | None = None,
    total_tokens: int | None = None,
    latency_ms: float | None = None,
) -> EvaluationReport:
    """
    Deterministic, zero-LLM-cost multi-dimensional evaluator for generated itineraries.

    Dimensions & Weights:
      - Completeness (35%): presence of all 8 required itinerary sections
      - Faithfulness (30%): critic confidence score penalized lightly for flagged claims
      - Tool Grounding (25%): recall of expected live tool categories for the query
      - Efficiency (10%): token budget (<= 3,500 tokens) & latency (<= 25s) adherence
    """
    validation = validation or {}
    tools_used = tools_used or []

    # 1. Completeness (0-100)
    missing: list[str] = []
    present = 0
    for section, pattern in _REQUIRED_SECTIONS.items():
        if pattern.search(plan or ""):
            present += 1
        else:
            missing.append(section)
    completeness = (present / len(_REQUIRED_SECTIONS)) * 100.0

    # 2. Tool Grounding / Selection Recall (0-100)
    expected_cats = infer_expected_tool_categories(query)
    used_cats = sorted({_TOOL_CATEGORY_MAP[t] for t in tools_used if t in _TOOL_CATEGORY_MAP})
    if expected_cats:
        matched = sum(1 for c in expected_cats if c in used_cats)
        tool_grounding = (matched / len(expected_cats)) * 100.0
    else:
        tool_grounding = 100.0

    # 3. Faithfulness (0-100) from Critic LLM
    raw_conf = validation.get("confidence_score")
    uncertain_claims = validation.get("uncertain_claims") or []
    if isinstance(raw_conf, (int, float)) and raw_conf >= 0:
        # Small penalty beyond 3 unverified claims
        extra_claim_penalty = max(0, len(uncertain_claims) - 3) * 3.0
        faithfulness = max(0.0, min(100.0, float(raw_conf) - extra_claim_penalty))
    else:
        faithfulness = 50.0  # neutral fallback when critic unavailable

    # 4. Efficiency (0-100) — token economy + latency
    tok_score = 100.0
    if total_tokens is not None and total_tokens > 0:
        if total_tokens <= 3000:
            tok_score = 100.0
        elif total_tokens >= 8000:
            tok_score = 20.0
        else:
            tok_score = 100.0 - ((total_tokens - 3000) / 5000.0) * 80.0

    lat_score = 100.0
    if latency_ms is not None and latency_ms > 0:
        if latency_ms <= 15000:
            lat_score = 100.0
        elif latency_ms >= 60000:
            lat_score = 20.0
        else:
            lat_score = 100.0 - ((latency_ms - 15000) / 45000.0) * 80.0

    efficiency = 0.6 * tok_score + 0.4 * lat_score

    # Weighted Composite Score
    overall = (
        0.35 * completeness
        + 0.30 * faithfulness
        + 0.25 * tool_grounding
        + 0.10 * efficiency
    )
    grade = _score_to_grade(overall)
    # Non-compensatory pass gate calibrated via meta-evaluation:
    # high section completeness must not mask low factual faithfulness (<60).
    passed = overall >= 70.0 and completeness >= 75.0 and faithfulness >= 60.0

    return EvaluationReport(
        completeness_score=completeness,
        tool_grounding_score=tool_grounding,
        faithfulness_score=faithfulness,
        efficiency_score=efficiency,
        overall_score=overall,
        grade=grade,
        passed=passed,
        missing_sections=missing,
        expected_tool_categories=expected_cats,
        used_tool_categories=used_cats,
    )


def record_evaluation_metrics(report: EvaluationReport, provider: str = "openai") -> None:
    """Publish evaluation scores and pass/fail counts to Prometheus & structured logs."""
    metrics.observe("tme_eval_score", report.overall_score, dimension="overall", provider=provider)
    metrics.observe("tme_eval_score", report.completeness_score, dimension="completeness", provider=provider)
    metrics.observe("tme_eval_score", report.tool_grounding_score, dimension="tool_grounding", provider=provider)
    metrics.observe("tme_eval_score", report.faithfulness_score, dimension="faithfulness", provider=provider)
    metrics.observe("tme_eval_score", report.efficiency_score, dimension="efficiency", provider=provider)
    metrics.inc("tme_eval_runs_total", passed=str(report.passed).lower(), grade=report.grade, provider=provider)

    logger.info(
        f"Itinerary Eval overall={report.overall_score:.1f} ({report.grade}) "
        f"completeness={report.completeness_score:.1f} grounding={report.tool_grounding_score:.1f} "
        f"faithfulness={report.faithfulness_score:.1f} efficiency={report.efficiency_score:.1f} "
        f"passed={report.passed}",
        extra={"extra_fields": {"evaluation": report.to_dict(), "provider": provider}},
    )
