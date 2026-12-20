from __future__ import annotations

from langchain_core.messages import HumanMessage, ToolMessage

from backend.core.token_tracker import estimate_cost_usd, estimate_tokens
from prompt_library.prompt import SYSTEM_PROMPT
from utils.context_compactor import (
    compact_google_places,
    compact_message_history,
    compact_tavily_result,
)
from utils.response_validator import _CRITIC_PROMPT

# Exact BEFORE baselines captured prior to optimization
BEFORE = {
    "system_prompt_chars": 1070,
    "system_prompt_tok": 268,
    "critic_template_chars": 1433,
    "critic_template_tok": 359,
    "google_places_tok": 198,
    "tavily_tok": 227,
    "react_3turn_input_tok": 2799,
    "critic_input_tok": 1134,
    "total_input_tok": 3933,
    "cost_usd_900_out": 0.001130,
}

RAW_GOOGLE_PLACES = """1. Eiffel Tower
Address: Champ de Mars, 5 Av. Anatole France, 75007 Paris, France
Google place ID: ChIJLU7jZClu5kcR4PcOOO6p3I0
Phone: +33 892 70 12 39
Website: https://www.toureiffel.paris/en
Rating: 4.7

2. Louvre Museum
Address: Rue de Rivoli, 75001 Paris, France
Google place ID: ChIJD3uTd9hx5kcR1IQvGfr8dbk
Phone: +33 1 40 20 50 50
Website: https://www.louvre.fr/en
Rating: 4.7

3. Musee d'Orsay
Address: Esplanade Valery Giscard d'Estaing, 75007 Paris, France
Google place ID: ChIJG5Q7t9hx5kcR3b8vGfr8dbk
Phone: +33 1 40 49 48 14
Website: https://www.musee-orsay.fr/en
Rating: 4.8

4. Arc de Triomphe
Address: Pl. Charles de Gaulle, 75008 Paris, France
Google place ID: ChIJjx37cOxv5kcRPWQuEW5ntdk
Phone: +33 1 55 37 73 77
Website: https://www.paris-arc-de-triomphe.fr/en
Rating: 4.7
"""

RAW_TAVILY_DICT = {
    "query": "Top tourist attractions in Paris",
    "follow_up_questions": None,
    "answer": "Top attractions in Paris include the Eiffel Tower, Louvre Museum, Notre-Dame Cathedral, Montmartre, and Seine River cruises.",
    "images": [],
    "results": [
        {
            "title": "Best Things to Do in Paris - Travel Guide",
            "url": "https://example.com/paris-attractions-complete-guide-2026",
            "content": "The Eiffel Tower, Louvre Museum, Musee d Orsay, and Sacre-Coeur in Montmartre are must-visit landmarks in Paris. Visitors also enjoy Le Marais and Sainte-Chapelle.",
            "score": 0.94,
            "raw_content": None,
        },
        {
            "title": "Hidden Gems in Paris",
            "url": "https://example.com/offbeat-paris-neighborhoods",
            "content": "Explore Canal Saint-Martin, Promenade Plantee, Rue Cremieux, and Parc des Buttes-Chaumont for an off-beat local experience.",
            "score": 0.89,
            "raw_content": None,
        },
    ],
    "response_time": 1.42,
    "request_id": "req-987654321-abcdef",
}


def pct_reduction(before: float, after: float) -> float:
    return ((before - after) / before) * 100.0 if before > 0 else 0.0


def main() -> None:
    after_sys_tok = estimate_tokens(SYSTEM_PROMPT.content)
    after_critic_tmpl_tok = estimate_tokens(_CRITIC_PROMPT)
    after_google = compact_google_places(RAW_GOOGLE_PLACES)
    after_tavily = compact_tavily_result(RAW_TAVILY_DICT)
    after_google_tok = estimate_tokens(after_google)
    after_tavily_tok = estimate_tokens(after_tavily)

    # Simulate the exact same 3-turn ReAct conversation using compact_message_history
    user_tok = 25
    t1 = after_sys_tok + user_tok
    t2_msgs = compact_message_history(
        [
            HumanMessage(content="x" * 100),
            ToolMessage(content=after_google, tool_call_id="1", name="search_attractions"),
            ToolMessage(content=after_google, tool_call_id="2", name="search_restaurants"),
            ToolMessage(content=after_tavily, tool_call_id="3", name="search_activities"),
            ToolMessage(content=after_tavily, tool_call_id="4", name="search_transportation"),
            ToolMessage(content="x" * 240, tool_call_id="5", name="get_weather_forecast"),
        ]
    )
    t2 = after_sys_tok + sum(estimate_tokens(str(m.content)) for m in t2_msgs)
    t3_msgs = compact_message_history(
        t2_msgs + [ToolMessage(content="x" * 200, tool_call_id="6", name="calculate_total_expense")]
    )
    t3 = after_sys_tok + sum(estimate_tokens(str(m.content)) for m in t3_msgs)

    after_react_input = t1 + t2 + t3
    # Critic now caps plan at 2,400 chars and includes concise TOOLS_CALLED (~15 tok)
    after_critic_input = after_critic_tmpl_tok + user_tok + 15 + estimate_tokens("x" * 2400)
    after_total_input = after_react_input + after_critic_input
    after_cost = estimate_cost_usd("gpt-4o-mini", after_total_input, 900)

    print("=== BEFORE vs AFTER TOKEN OPTIMIZATION BENCHMARK (Estimated @ 4 chars/tok) ===")
    rows = [
        ("SYSTEM_PROMPT (per turn)", BEFORE["system_prompt_tok"], after_sys_tok),
        ("_CRITIC_PROMPT template", BEFORE["critic_template_tok"], after_critic_tmpl_tok),
        ("Google Places tool output", BEFORE["google_places_tok"], after_google_tok),
        ("Tavily tool output", BEFORE["tavily_tok"], after_tavily_tok),
        ("3-Turn ReAct Input Tokens", BEFORE["react_3turn_input_tok"], after_react_input),
        ("Critic Input Tokens", BEFORE["critic_input_tok"], after_critic_input),
        ("TOTAL Input Tokens / Trip", BEFORE["total_input_tok"], after_total_input),
    ]
    for label, b, a in rows:
        print(f"  {label:<28} | before={b:>5} | after={a:>5} | saved={b-a:>5} ({pct_reduction(b, a):>5.1f}%)")
    print(
        f"  {'Est. Cost (USD, 900 out)':<28} | before=${BEFORE['cost_usd_900_out']:.6f} | "
        f"after=${after_cost:.6f} | saved={pct_reduction(BEFORE['cost_usd_900_out'], after_cost):>5.1f}%"
    )


if __name__ == "__main__":
    main()
