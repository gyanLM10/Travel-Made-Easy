from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from backend.core.metrics import metrics
from backend.core.token_tracker import (
    record_token_metrics,
    summarize_langgraph_messages,
    summarize_single_llm_call,
)
from prompt_library.prompt import SYSTEM_PROMPT
from tools.currency_conversion_tool import CurrencyConverterTool
from tools.expense_calculator_tool import CalculatorTool
from tools.weather_info_tool import WeatherInfoTool
from utils.context_compactor import (
    compact_google_places,
    compact_message_history,
    compact_tavily_result,
)


def test_google_places_compaction_preserves_facts():
    raw = """1. Eiffel Tower
Address: Champ de Mars, 5 Av. Anatole France, 75007 Paris
Google place ID: ChIJLU7jZClu5kcR4PcOOO6p3I0
Phone: +33 892 70 12 39
Website: https://www.toureiffel.paris/en
Rating: 4.7

2. Louvre Museum
Address: Rue de Rivoli, 75001 Paris
Google place ID: ChIJD3uTd9hx5kcR1IQvGfr8dbk
Phone: +33 1 40 20 50 50
Website: https://www.louvre.fr/en
Rating: 4.7
"""
    compacted = compact_google_places(raw)
    assert len(compacted) < len(raw)
    # Factual info preserved
    assert "Eiffel Tower" in compacted
    assert "Louvre Museum" in compacted
    assert "Rating: 4.7" in compacted
    assert "Rue de Rivoli" in compacted
    # Non-essential boilerplate stripped
    assert "Google place ID" not in compacted
    assert "https://www.louvre.fr" not in compacted
    assert "+33 1 40 20 50 50" not in compacted


def test_tavily_compaction_strips_dict_metadata():
    raw_dict = {
        "query": "Top attractions in Paris",
        "answer": "Visit the Eiffel Tower, Louvre Museum, and Montmartre.",
        "results": [
            {
                "title": "Paris Guide",
                "url": "https://example.com/very-long-url",
                "content": "Eiffel Tower and Musee d'Orsay are top picks.",
                "score": 0.95,
            }
        ],
        "response_time": 1.2,
        "request_id": "abc-123",
    }
    compacted = compact_tavily_result(raw_dict)
    assert "Eiffel Tower" in compacted
    assert "Musee d'Orsay" in compacted
    assert "request_id" not in compacted
    assert "https://example.com" not in compacted


def test_message_history_deduplication_and_older_compaction():
    long_old = "Attractions: " + ("Musee d'Orsay, Louvre, Notre-Dame. " * 25)
    msgs = [
        HumanMessage(content="3-day trip to Paris"),
        ToolMessage(content=long_old, tool_call_id="1", name="search_attractions"),
        ToolMessage(content=long_old, tool_call_id="2", name="search_attractions"),
        ToolMessage(content="Weather: 18C clear", tool_call_id="3", name="get_current_weather"),
        ToolMessage(content="Hotels: $150/night", tool_call_id="4", name="search_restaurants"),
        ToolMessage(content="FX: 0.92 EUR", tool_call_id="5", name="convert_currency"),
        ToolMessage(content="Total: 900 USD", tool_call_id="6", name="calculate_total_expense"),
    ]
    compacted = compact_message_history(msgs, keep_recent_tool_messages=4, older_tool_char_cap=120)
    # First old tool message compacted to <= 120 chars
    assert len(compacted[1].content) <= 120
    # Second identical old tool message deduplicated
    assert "Duplicate tool result omitted" in compacted[2].content
    # Most recent 4 tool messages preserved intact
    assert compacted[3].content == "Weather: 18C clear"
    assert compacted[6].content == "Total: 900 USD"


def test_token_tracker_distinguishes_provider_vs_estimated_and_records_metrics():
    # Exact provider-reported usage
    ai_exact = AIMessage(
        content="Here is your Paris itinerary.",
        usage_metadata={"input_tokens": 420, "output_tokens": 180, "total_tokens": 600},
        tool_calls=[{"name": "get_current_weather", "args": {"city": "Paris"}, "id": "tc1"}],
    )
    exact_summary = summarize_langgraph_messages(
        [HumanMessage(content="Paris"), ai_exact],
        provider="openai",
        model_name="gpt-4o-mini",
        system_prompt_text=SYSTEM_PROMPT.content,
    )
    assert exact_summary.usage_source == "provider"
    assert exact_summary.input_tokens == 420
    assert exact_summary.output_tokens == 180
    assert exact_summary.total_tokens == 600
    assert exact_summary.tool_calls == ["get_current_weather"]
    assert exact_summary.estimated_cost_usd > 0

    # Estimated fallback when usage_metadata is missing
    ai_no_meta = AIMessage(content="Fallback response without provider usage.")
    est_summary = summarize_single_llm_call(
        response=ai_no_meta,
        prompt_text="Prompt text here",
        provider="groq",
        model_name="llama-3.1-8b-instant",
    )
    assert est_summary.usage_source == "estimated"
    assert est_summary.total_tokens > 0

    record_token_metrics("planner", exact_summary)
    prom = metrics.render_prometheus()
    assert 'tme_llm_tokens_total{direction="input",model="gpt-4o-mini",provider="openai",role="planner",source="provider"}' in prom
    assert 'tme_llm_cost_usd_total{model="gpt-4o-mini",provider="openai",role="planner",source="provider"}' in prom


def test_weather_daily_aggregation_and_prompt_requirements_preserved():
    # Verify all required itinerary elements remain in optimized SYSTEM_PROMPT
    prompt_lower = SYSTEM_PROMPT.content.lower()
    for required in ("two plans", "off-beat", "day-by-day", "hotels", "restaurants", "transportation", "weather", "cost breakdown", "daily budget", "markdown"):
        assert required in prompt_lower

    # Verify daily weather aggregation compresses 40 3-hour slices into 5 daily lines
    wt = WeatherInfoTool()
    fake_forecast = [
        {"datetime": f"2026-12-{20 + d:02d} {h:02d}:00:00", "temperature": 15 + h * 0.5, "weather": "clear sky"}
        for d in range(5)
        for h in (0, 3, 6, 9, 12, 15, 18, 21)
    ]
    wt.weather_service.get_forecast_weather = lambda city, days=5: fake_forecast
    forecast_tool = wt.weather_tool_list[1]
    out = forecast_tool.invoke({"city": "Paris"})
    lines = out.strip().splitlines()
    assert len(lines) == 6  # 1 header + 5 distinct days
    assert "2026-12-20" in out and "2026-12-24" in out

    # Confirm non-place tools still expose all expected tool functions
    assert len(wt.weather_tool_list) == 2
    assert len(CalculatorTool().calculator_tool_list) == 3
    assert len(CurrencyConverterTool().currency_converter_tool_list) == 1
