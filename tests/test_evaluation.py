from __future__ import annotations

from backend.core.evaluator import (
    evaluate_itinerary,
    infer_expected_tool_categories,
    record_evaluation_metrics,
)
from backend.core.metrics import metrics


def test_complete_well_grounded_itinerary_scores_grade_a():
    plan = """
## Mainstream Tourist Itinerary
### Day 1: Eiffel Tower & Louvre
- **Hotel:** Hotel Le Marais (~$180/night)
- **Attractions:** Eiffel Tower, Louvre Museum
- **Restaurants:** Cafe de Flore ($25-40)
- **Transport:** Paris Metro & walking
- **Weather:** 18-23°C, partly cloudy

## Off-Beat Local Itinerary
### Day 1: Canal Saint-Martin & Le Marais hidden gems
- **Cost Breakdown & Daily Budget:** Total approx. $750 (~$250/day)
"""
    report = evaluate_itinerary(
        query="3-day trip to Paris with budget breakdown in EUR",
        plan=plan,
        validation={"confidence_score": 88, "uncertain_claims": ["Museum hours may vary"]},
        tools_used=[
            "get_weather_forecast",
            "search_attractions",
            "search_restaurants",
            "calculate_total_expense",
            "convert_currency",
        ],
        total_tokens=2200,
        latency_ms=11000,
    )
    assert report.completeness_score == 100.0
    assert report.tool_grounding_score == 100.0
    assert report.faithfulness_score == 88.0
    assert report.efficiency_score == 100.0
    assert report.overall_score >= 95.0
    assert report.grade == "A"
    assert report.passed is True
    assert report.missing_sections == []


def test_incomplete_ungrounded_itinerary_fails_evaluation():
    report = evaluate_itinerary(
        query="5-day budget trip to Tokyo converting USD to JPY",
        plan="Visit Shibuya and Shinjuku in Tokyo. Have fun!",
        validation={"confidence_score": 40, "uncertain_claims": ["a", "b", "c", "d", "e"]},
        tools_used=[],
        total_tokens=9000,
        latency_ms=65000,
    )
    assert report.passed is False
    assert report.grade == "F"
    assert report.tool_grounding_score == 0.0
    assert "dual_itinerary" in report.missing_sections
    assert "weather" in report.missing_sections
    assert "cost_breakdown" in report.missing_sections
    assert report.efficiency_score == 20.0


def test_infer_expected_tool_categories_and_prometheus_export():
    cats = infer_expected_tool_categories("4-day trip to Kyoto with USD to JPY currency budget")
    assert set(cats) == {"places", "weather", "budget", "currency"}

    report = evaluate_itinerary(
        query="Weekend in Rome",
        plan="Day 1: Colosseum hotel restaurant metro weather 22°C cost $300 off-beat Trastevere.",
        validation={"confidence_score": 82, "uncertain_claims": []},
        tools_used=["get_current_weather", "search_attractions"],
        total_tokens=2100,
        latency_ms=9000,
    )
    record_evaluation_metrics(report, provider="openai")
    prom = metrics.render_prometheus()
    assert 'tme_eval_score_count{dimension="overall",provider="openai"}' in prom
    assert 'tme_eval_runs_total{grade="A",passed="true",provider="openai"}' in prom
