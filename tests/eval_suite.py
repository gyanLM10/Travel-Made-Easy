from __future__ import annotations

import statistics

from backend.core.evaluator import evaluate_itinerary

GOLDEN_CASES = [
    {
        "name": "Paris 3-Day Budget + EUR",
        "query": "3-day trip to Paris with budget breakdown in EUR",
        "plan": (
            "## Mainstream Tourist Itinerary\n### Day 1: Eiffel Tower & Louvre\n"
            "Hotels: Hotel Le Marais (~€160/night). Restaurants: Bistro Paul Bert (€30-45). "
            "Transport: Metro pass. Weather: 17-22°C, clear.\n"
            "## Off-Beat Local Itinerary\nExplore Canal Saint-Martin & Rue Cremieux.\n"
            "Cost Breakdown: Total €900 (~€300/day)."
        ),
        "validation": {"confidence_score": 86, "uncertain_claims": ["Louvre ticket ~€22"]},
        "tools_used": ["get_weather_forecast", "search_attractions", "search_restaurants", "calculate_total_expense", "convert_currency"],
        "total_tokens": 2273,
        "latency_ms": 14500,
    },
    {
        "name": "Tokyo 5-Day Culture + JPY",
        "query": "5-day trip to Tokyo converting USD to JPY with food and hidden gems",
        "plan": (
            "## Mainstream Itinerary\n### Day 1: Shibuya, Meiji Shrine, Senso-ji\n"
            "Hotels: Shinjuku Granbell (~$140/night). Restaurants: Ichiran & Tsukiji cafes ($15-35). "
            "Transport: Suica card + JR Yamanote train. Weather: 14-19°C, sunny.\n"
            "## Off-Beat Itinerary\nShimokitazawa vintage streets & Yanaka Ginza.\n"
            "Daily Budget: ~$220/day, Total ~$1,100."
        ),
        "validation": {"confidence_score": 84, "uncertain_claims": ["JR Pass rates vary"]},
        "tools_used": ["get_weather_forecast", "search_attractions", "search_restaurants", "convert_currency", "calculate_daily_expense_budget"],
        "total_tokens": 2410,
        "latency_ms": 16200,
    },
    {
        "name": "Jaipur 2-Day Weekend",
        "query": "2-day weekend trip to Jaipur with budget breakdown",
        "plan": (
            "## Tourist Itinerary\n### Day 1: Amber Fort & Hawa Mahal\n"
            "Stay: Pearl Palace Heritage (~$55/night). Dining: Chokhi Dhani ($15-25). "
            "Transport: Auto-rickshaw & Uber. Weather: 24-31°C, sunny.\n"
            "## Off-Beat Gems\nPanna Meena ka Kund & Johari Bazaar.\n"
            "Total Expense: ~$240 (~$120/day)."
        ),
        "validation": {"confidence_score": 78, "uncertain_claims": ["Fort entry fees"]},
        "tools_used": ["get_current_weather", "search_attractions", "calculate_total_expense"],
        "total_tokens": 2150,
        "latency_ms": 13800,
    },
    {
        "name": "Bali 4-Day Relaxing (Missing FX)",
        "query": "4-day relaxing trip to Bali with beaches and cafes",
        "plan": (
            "## Popular Route\n### Day 1: Uluwatu Temple & Seminyak Beach\n"
            "Resort: Alila Seminyak (~$190/night). Cafes: Revolver Espresso ($10-20). "
            "Transport: Private scooter/driver. Weather: 27-30°C, scattered rain.\n"
            "## Off-Beat Local Alternative\nSidemen Valley rice terraces & Amed.\n"
            "Estimated Budget: ~$950 total (~$238/day)."
        ),
        "validation": {"confidence_score": 82, "uncertain_claims": []},
        "tools_used": ["get_weather_forecast", "search_attractions", "search_activities"],
        "total_tokens": 2300,
        "latency_ms": 15000,
    },
    {
        "name": "Negative Control (Weak Draft)",
        "query": "4-day budget trip to London",
        "plan": "Visit Big Ben and London Eye. Eat fish and chips.",
        "validation": {"confidence_score": 42, "uncertain_claims": ["a", "b", "c", "d"]},
        "tools_used": [],
        "total_tokens": 6200,
        "latency_ms": 48000,
    },
]


def main() -> None:
    print("=" * 112)
    print("TRAVEL-MADE-EASY MULTI-DIMENSIONAL EVALUATION SCORECARD (Offline Golden Suite)")
    print("=" * 112)
    print(
        f"{'Scenario':<34} | {'Comp':>5} | {'Tool':>5} | {'Faith':>5} | {'Eff':>5} | {'Overall':>7} | {'Grade':>5} | {'Pass':>5}"
    )
    print("-" * 112)

    reports = []
    for case in GOLDEN_CASES:
        r = evaluate_itinerary(
            query=case["query"],
            plan=case["plan"],
            validation=case["validation"],
            tools_used=case["tools_used"],
            total_tokens=case["total_tokens"],
            latency_ms=case["latency_ms"],
        )
        reports.append((case["name"], r))
        print(
            f"{case['name']:<34} | {r.completeness_score:>5.1f} | {r.tool_grounding_score:>5.1f} | "
            f"{r.faithfulness_score:>5.1f} | {r.efficiency_score:>5.1f} | {r.overall_score:>7.1f} | "
            f"{r.grade:>5} | {'PASS' if r.passed else 'FAIL':>5}"
        )

    valid_reports = [r for name, r in reports if "Negative Control" not in name]
    pass_rate = sum(1 for r in valid_reports if r.passed) / len(valid_reports) * 100.0
    print("-" * 112)
    print(
        f"Valid Scenarios Aggregate (n={len(valid_reports)}): "
        f"Pass Rate={pass_rate:.1f}% | "
        f"Mean Overall={statistics.mean(r.overall_score for r in valid_reports):.1f} | "
        f"Mean Completeness={statistics.mean(r.completeness_score for r in valid_reports):.1f} | "
        f"Mean Grounding={statistics.mean(r.tool_grounding_score for r in valid_reports):.1f} | "
        f"Mean Faithfulness={statistics.mean(r.faithfulness_score for r in valid_reports):.1f}"
    )
    print("=" * 112)


if __name__ == "__main__":
    main()
