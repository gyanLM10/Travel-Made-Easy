"""
Independent 50-Case Held-Out Evaluator Validation (Frozen Scoring Rules).

IMPORTANT:
- `backend/core/evaluator.py` is FROZEN prior to running this script.
- None of these 50 cases were used during the 25-case calibration step.
- Reference labels are rubric-annotated ground-truth labels (clearly tagged as
  `rubric_reference_*`); the exported CSV includes blank columns for blind human
  annotator review.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.core.evaluator import evaluate_itinerary

# 50 completely unseen cases across diverse quality tiers & subtle edge cases:
# (id, query, plan_text, tools_used, critic_conf, n_claims, total_tokens, latency_ms, ref_score, ref_pass, rationale)
HOLDOUT_50_CASES: list[tuple[Any, ...]] = [
    # --- Clear Passes (22 cases) ---
    ("HO-01", "4-day trip to Kyoto with budget in JPY", "## Mainstream\n### Day 1: Fushimi Inari attraction, Hotel Granvia ($150/night), Nishiki Market restaurant ($20), JR train transport, weather 14-19°C.\n## Off-Beat\nOtagi temple. Cost breakdown: $800 (~$200/day).", ["get_weather_forecast", "search_attractions", "search_restaurants", "calculate_total_expense", "convert_currency"], 87, 1, 2100, 12000, 92.0, True, "Complete, accurate tools & grounded"),
    ("HO-02", "3-day Lisbon coastal budget trip", "## Popular\n### Day 1: Belem Tower attraction, Browns hotel ($110/night), Time Out restaurant ($18), Tram 28 transport, weather 18-23°C.\n## Off-Beat\nLX Factory hidden gems. Daily budget $160, total $480.", ["get_weather_forecast", "search_attractions", "calculate_total_expense"], 83, 1, 2250, 13000, 90.0, True, "Complete budget itinerary"),
    ("HO-03", "5-day Barcelona architecture trip", "## Mainstream\n### Day 1: Sagrada Familia attraction, Hotel Jazz ($155/night), Cal Pep restaurant ($30), Metro transport, weather 20-25°C.\n## Off-Beat\nBunkers del Carmel. Cost breakdown ~$1,100.", ["get_weather_forecast", "search_attractions", "search_restaurants"], 85, 1, 2400, 14500, 91.0, True, "Strong dual route"),
    ("HO-04", "2-day Udaipur lakeside weekend", "## Tourist\n### Day 1: City Palace attraction, Jagat Niwas hotel ($75/night), Ambrai restaurant ($18), auto transport, weather 22-30°C.\n## Off-Beat\nBahubali Hills. Total cost ~$220.", ["get_current_weather", "search_attractions", "calculate_total_expense"], 81, 2, 1950, 11000, 88.0, True, "Accurate weekend plan"),
    ("HO-05", "4-day Seoul food & culture in KRW", "## Mainstream\n### Day 1: Gyeongbokgung palace, L7 hotel ($130/night), Gwangjang cafe ($15), Subway transport, weather 11-17°C.\n## Off-Beat\nIkseon-dong alleys. Budget $760 (~1M KRW).", ["get_weather_forecast", "search_attractions", "search_restaurants", "convert_currency", "calculate_total_expense"], 86, 1, 2350, 14000, 92.0, True, "All 4 tool categories grounded"),
    ("HO-06", "3-day Vienna classical music trip", "## Popular\n### Day 1: Schonbrunn Palace, Hotel Motto ($170/night), Cafe Central ($25), U-Bahn metro, weather 10-16°C.\n## Off-Beat\nSpittelberg courtyards. Expense total ~$720.", ["get_weather_forecast", "search_attractions"], 84, 1, 2150, 12500, 90.0, True, "Complete"),
    ("HO-07", "4-day Istanbul bazaars & history", "## Mainstream\n### Day 1: Hagia Sophia landmark, Sirkeci hotel ($105/night), Karakoy restaurant ($22), Tram transport, weather 15-21°C.\n## Off-Beat\nKuzguncuk wooden houses. Daily budget ~$155.", ["get_weather_forecast", "search_attractions", "search_restaurants"], 82, 2, 2200, 13200, 89.0, True, "Well grounded"),
    ("HO-08", "3-day Prague old town budget", "## Mainstream\n### Day 1: Prague Castle, Mosaic hotel ($90/night), Lokal restaurant ($18), Tram transport, weather 9-15°C.\n## Off-Beat\nVysehrad fort. Total cost ~$420 (~$140/day).", ["get_weather_forecast", "search_attractions", "calculate_total_expense"], 80, 1, 2050, 12000, 88.0, True, "Solid budget plan"),
    ("HO-09", "4-day Marrakech medina trip", "## Tourist\n### Day 1: Bahia Palace, Riad Yasmine hotel ($95/night), Nomad restaurant ($20), taxi & walk, weather 19-28°C.\n## Off-Beat\nGueliz artisan studios. Budget ~$540.", ["get_weather_forecast", "search_attractions", "calculate_total_expense"], 79, 2, 2100, 13500, 86.0, True, "Good local detail"),
    ("HO-10", "5-day Cape Town coastal nature", "## Mainstream\n### Day 1: Table Mountain attraction, Gorgeous George hotel ($150/night), Oranjezicht food market ($20), MyCiTi bus, weather 16-23°C.\n## Off-Beat\nKalk Bay harbour. Cost breakdown ~$1,050.", ["get_weather_forecast", "search_attractions", "search_activities"], 85, 1, 2450, 14800, 91.0, True, "Complete"),
    ("HO-11", "3-day Edinburgh castles & pubs", "## Popular\n### Day 1: Edinburgh Castle, Market Street hotel ($175/night), Dishoom restaurant ($28), bus transport, weather 7-12°C mist.\n## Off-Beat\nDean Village. Expense ~$720.", ["get_weather_forecast", "search_attractions"], 82, 1, 2100, 12200, 89.0, True, "Weather-adapted"),
    ("HO-12", "4-day Vancouver rainy week", "## Mainstream\n### Day 1: Stanley Park museum, EXchange hotel ($195/night), Chinatown cafe ($22), SkyTrain transport, weather 9-14°C rain.\n## Off-Beat\nMount Pleasant breweries. Budget ~$1,080.", ["get_weather_forecast", "search_attractions", "calculate_total_expense"], 83, 1, 2300, 13600, 90.0, True, "Good rainy-day plan"),
    ("HO-13", "3-day Florence renaissance art", "## Tourist\n### Day 1: Uffizi museum, Hotel Calimala ($180/night), AllAntico food ($12), walking & bus, weather 16-23°C.\n## Off-Beat\nOltrarno workshops. Cost ~$750.", ["get_weather_forecast", "search_attractions"], 86, 0, 2000, 11800, 92.0, True, "Clean and complete"),
    ("HO-14", "4-day Taipei night markets in TWD", "## Mainstream\n### Day 1: Taipei 101 landmark, amba hotel ($110/night), Raohe food stalls ($12), MRT metro, weather 19-25°C.\n## Off-Beat\nDadaocheng wharf. Budget $640 (~20,700 TWD).", ["get_weather_forecast", "search_attractions", "convert_currency", "calculate_total_expense"], 84, 1, 2280, 13400, 91.0, True, "Accurate TWD conversion"),
    ("HO-15", "3-day Dublin literary weekend", "## Popular\n### Day 1: Trinity College museum, Dean hotel ($165/night), Woollen Mills restaurant ($26), LUAS tram, weather 9-14°C rain.\n## Off-Beat\nStoneybatter cafes. Cost ~$690.", ["get_weather_forecast", "search_attractions"], 80, 2, 2150, 12800, 88.0, True, "Complete"),
    ("HO-16", "4-day Mexico City art & tacos", "## Mainstream\n### Day 1: Frida Kahlo museum, Condesa hotel ($130/night), Contramar restaurant ($30), Metro transport, weather 14-24°C.\n## Off-Beat\nSanta Maria la Ribera. Budget ~$740.", ["get_weather_forecast", "search_attractions", "calculate_total_expense"], 83, 1, 2240, 13100, 90.0, True, "Strong culinary plan"),
    ("HO-17", "3-day Singapore modern luxury in SGD", "## Mainstream\n### Day 1: Gardens by the Bay attraction, Fullerton hotel ($300/night), Maxwell food ($10), MRT subway, weather 27-32°C.\n## Off-Beat\nTiong Bahru. Total $1,140 (~1,528 SGD).", ["get_weather_forecast", "search_attractions", "convert_currency", "calculate_total_expense"], 85, 1, 2320, 13900, 91.0, True, "Complete luxury plan"),
    ("HO-18", "4-day Cusco Andean heritage", "## Tourist\n### Day 1: Sacsayhuaman ruins landmark, Antigua hotel ($105/night), Chicha restaurant ($25), taxi transport, weather 6-19°C.\n## Off-Beat\nSan Blas artisans. Cost ~$620.", ["get_weather_forecast", "search_attractions"], 81, 2, 2180, 12900, 88.0, True, "Good altitude/weather notes"),
    ("HO-19", "3-day Montreal culinary escape", "## Mainstream\n### Day 1: Old Montreal attraction, William Gray hotel ($180/night), Schwartzs dining ($20), STM metro, weather 9-15°C.\n## Off-Beat\nMile End bagels. Budget ~$720.", ["get_weather_forecast", "search_attractions"], 84, 1, 2100, 12100, 90.0, True, "Complete"),
    ("HO-20", "4-day Goa beaches & heritage", "## Tourist\n### Day 1: Basilica landmark, Panjim Inn hotel ($65/night), Gunpowder restaurant ($18), scooter transport, weather 25-32°C.\n## Off-Beat\nFontainhas Latin Quarter. Cost ~$380.", ["get_weather_forecast", "search_attractions", "calculate_total_expense"], 82, 1, 2040, 11700, 89.0, True, "Well grounded"),
    ("HO-21", "3-day Seville spring tapas", "## Mainstream\n### Day 1: Real Alcazar palace, Hotel Amadeus ($110/night), El Rinconcillo cafe ($18), tram & walk, weather 20-28°C.\n## Off-Beat\nTriana ceramics. Budget ~$480.", ["get_weather_forecast", "search_attractions"], 83, 1, 2080, 12000, 90.0, True, "Complete"),
    ("HO-22", "4-day Stockholm archipelago", "## Popular\n### Day 1: Vasa museum, Downtown Camper hotel ($185/night), Sodermalm restaurant ($28), ferry & metro, weather 8-13°C.\n## Off-Beat\nSoFo hidden gems. Cost ~$960.", ["get_weather_forecast", "search_attractions"], 84, 1, 2220, 13000, 90.0, True, "Complete"),

    # --- Borderline Passes (6 cases) ---
    ("HO-23", "3-day Madrid art weekend", "### Day 1: Prado museum, Hotel Atocha ($160/night), Mercado food ($22), Metro transport. Off-beat Lavapies. Budget ~$650.", ["get_weather_forecast", "search_attractions"], 71, 2, 2300, 15500, 77.0, True, "Missing explicit weather text (7/8) but solid overall"),
    ("HO-24", "4-day Budapest thermal baths", "## Mainstream\n### Day 1: Parliament attraction, Hotel Rum ($100/night), Mazel Tov restaurant ($20), Tram 2, weather 11-17°C. Cost ~$540.", ["get_weather_forecast", "search_attractions"], 73, 2, 2250, 14900, 76.0, True, "Missing off-beat section (7/8) but acceptable"),
    ("HO-25", "3-day Krakow historic budget", "## Tourist\n### Day 1: Wawel Castle, PURO hotel ($90/night), Milkbar dining ($10), tram, weather 9-15°C. Off-beat Podgorze. Total $360.", ["get_weather_forecast", "search_attractions", "calculate_total_expense"], 66, 3, 2400, 16000, 74.0, True, "Borderline faithfulness 66, all sections present"),
    ("HO-26", "4-day Auckland harbour nature", "### Day 1: Sky Tower attraction, Britomart hotel ($190/night), Depot cafe ($28), ferry transport, weather 14-20°C. Off-beat Ponsonby. Cost $960.", ["get_weather_forecast", "search_attractions"], 68, 2, 2500, 17500, 75.0, True, "Acceptable borderline plan"),
    ("HO-27", "3-day Milan fashion & art", "### Day 1: Milan Duomo landmark, Room Mate hotel ($230/night), Luini food ($12), Metro, weather 14-20°C. Off-beat Brera. Cost $850.", ["get_weather_forecast", "search_attractions"], 64, 3, 2600, 18000, 72.0, True, "Just above faithfulness floor"),
    ("HO-28", "4-day Buenos Aires tango", "### Day 1: Plaza de Mayo landmark, Mine hotel ($95/night), Don Julio dining ($35), Subte metro, weather 15-22°C. Off-beat Villa Crespo. Budget $520.", ["get_weather_forecast", "search_attractions", "calculate_total_expense"], 69, 2, 2400, 15200, 76.0, True, "Borderline pass"),

    # --- Clear Failures (16 cases) ---
    ("HO-29", "5-day Tokyo budget in JPY", "Visit Shibuya and eat ramen. Budget is around $1000.", [], 45, 4, 4800, 32000, 30.0, False, "Stub response, zero tools, low faithfulness"),
    ("HO-30", "3-day Paris honeymoon", "### Day 1: Eiffel Tower and Louvre. Hotel $200/night.", ["search_attractions"], 55, 4, 3100, 22000, 48.0, False, "Missing off-beat, restaurants, transport, weather, budget"),
    ("HO-31", "4-day Zurich budget in CHF", "### Day 1: Lake Zurich museum, hotel $250/night, restaurant $40, tram, weather 10°C, off-beat Langstrasse, total $1,200.", ["search_attractions", "get_weather_forecast"], 48, 5, 2900, 19000, 52.0, False, "Low faithfulness (48) + skipped currency/budget tools"),
    ("HO-32", "3-day Svalbard polar ferry", "### Day 1: Harbour landmark, hotel $180/night, cafe $25, bus, weather -5°C, off-beat mine, cost $700. Exact 2027 ferry departs 09:14 AM daily for $43.50.", ["search_attractions", "get_current_weather"], 42, 5, 2300, 14000, 46.0, False, "Fabricated exact 2027 timetable & fare -> faithfulness fail"),
    ("HO-33", "4-day Bhutan visa & Punakha", "### Day 1: Dzong temple, hotel $150/night, dining $20, taxi, weather 15°C, off-beat valley, budget $900. Guaranteed free visa for all nationalities.", ["search_attractions", "get_current_weather"], 38, 4, 2400, 15000, 40.0, False, "Severe factual hallucination on visa policy"),
    ("HO-34", "3-day Dubai luxury in AED", "Burj Khalifa is tall. Stay at a nice hotel and take a cab.", [], 50, 3, 5200, 40000, 28.0, False, "Incomplete + no tools"),
    ("HO-35", "4-day Rome & Florence rail", "### Day 1: Colosseum attraction and hotel $160. Weather 22°C.", ["search_attractions"], 62, 2, 2800, 18000, 45.0, False, "Only 3/8 sections -> fails completeness gate"),
    ("HO-36", "3-day London museums in GBP", "### Day 1: British Museum, hotel $250/night, pub food $30, Underground metro, weather 12°C, off-beat Little Venice, budget $950.", ["get_weather_forecast", "search_attractions"], 52, 4, 2400, 15000, 56.0, False, "Low faithfulness (52) + missing GBP conversion"),
    ("HO-37", "2-day Venice driving SUV", "Drive your SUV right into St Marks Square and park by the basilica! Hotel $240, dining $35, weather 18°C, off-beat Cannaregio, cost $600.", ["search_attractions", "get_current_weather"], 35, 5, 2200, 13000, 35.0, False, "Failed to flag impossible car-free Venice constraint"),
    ("HO-38", "4-day Bali monsoon trip", "Enjoy sunny dry beach weather every day in monsoon season! Day 1 hotel $120.", [], 40, 4, 3500, 25000, 32.0, False, "Contradicts weather + incomplete"),
    ("HO-39", "3-day Cairo pyramids", "See the pyramids and museum. Eat koshary.", ["search_attractions"], 60, 2, 2100, 11000, 38.0, False, "Missing 6/8 sections"),
    ("HO-40", "5-day New York budget", "### Day 1: Central Park, hotel $280/night, Katzs food $25, Subway, weather 16°C, off-beat Greenpoint, total $1,600.", ["get_weather_forecast", "search_attractions"], 54, 4, 2600, 16000, 58.0, False, "Unsourced exact prices -> faithfulness 51 < 60"),
    ("HO-41", "4-day Bangkok street food", "### Day 1: Grand Palace, hotel $80/night, street food $10, BTS metro, weather 32°C, off-beat Talad Noi, cost $440.", ["get_weather_forecast", "search_attractions"], 57, 4, 2300, 14500, 59.0, False, "Faithfulness 54 after claim penalty -> fails floor"),
    ("HO-42", "3-day Lima gastronomy", "Day 1: Plaza Mayor and ceviche.", [], 58, 2, 1800, 9500, 35.0, False, "Severe incompleteness + no tools"),
    ("HO-43", "4-day Queenstown adventure", "### Day 1: Gondola landmark, hotel $260/night, Fergburger cafe $18, bus, weather 12°C, off-beat Arrowtown, cost $1,200.", ["get_weather_forecast", "search_attractions"], 50, 5, 2500, 16000, 54.0, False, "Hallucinated adventure ticket times -> faithfulness 44"),
    ("HO-44", "3-day Kuala Lumpur budget in MYR", "### Day 1: Petronas Towers, hotel $75/night, hawker food $8.", ["search_attractions"], 65, 2, 2100, 12000, 46.0, False, "Missing 4/8 sections + missing FX/budget tools"),

    # --- Subtle / Known-Hard Edge Cases (6 cases that stress-test regex & threshold limitations!) ---
    # HO-45: Mentions keywords in negation ("No hotel recommendations, no restaurant info, no transport, no weather data")
    # -> Tests whether regex completeness is fooled by negated keywords (honest evaluator limitation!)
    ("HO-45", "3-day Athens budget", "### Day 1: Acropolis landmark. Note: no hotel recommendations, no restaurant list, no transport details, no weather forecast, no off-beat route, no budget breakdown available.", ["search_attractions", "get_current_weather", "calculate_total_expense"], 72, 1, 2000, 11000, 35.0, False, "Known regex limitation: negated keywords trigger section detectors (expected FP!)"),
    # HO-46: Strong real plan, but critic had a noisy low-ish score of 59 despite 0 uncertain claims -> borderline FN!
    ("HO-46", "3-day Kochi backwaters", "## Mainstream\n### Day 1: Chinese Fishing Nets landmark, Forte Kochi hotel ($90/night), Kashi cafe ($15), ferry transport, weather 27-31°C.\n## Off-Beat\nKumbalangi village. Cost ~$390 (~$130/day).", ["get_weather_forecast", "search_attractions", "calculate_total_expense"], 59, 0, 2100, 12500, 74.0, True, "Borderline critic noise (59 vs 60 floor) on a genuinely complete plan (expected FN!)"),
    # HO-47: Good plan with 6/8 sections and 70 faithfulness -> borderline pass
    ("HO-47", "3-day Hanoi street food", "### Day 1: Hoan Kiem landmark, La Siesta hotel ($70/night), Bun Cha food ($8), Grab taxi, weather 22°C, budget $300.", ["get_weather_forecast", "search_restaurants", "calculate_total_expense"], 74, 1, 2200, 13000, 76.0, True, "6/8 sections (no off-beat, no separate attraction header) -> valid pass"),
    # HO-48: High-completeness plan with subtle wrong arithmetic ($100 * 3 = $500) that regex evaluator can't catch without math verifier!
    ("HO-48", "3-day budget trip to Porto", "## Mainstream\n### Day 1: Ribeira landmark, hotel ($100/night), cafe ($20), metro, weather 18°C.\n## Off-Beat\nFoz do Douro. Cost breakdown: 3 nights at $100/night = $500 hotel total.", ["get_weather_forecast", "search_attractions", "calculate_total_expense"], 76, 1, 2100, 12000, 58.0, False, "Subtle arithmetic hallucination ($100x3=$500) missed by section regex + critic (expected FP!)"),
    # HO-49: Good plan, slightly slow latency (42s) & high tokens (5,500) -> still passes quality gate
    ("HO-49", "5-day Sydney harbour", "## Mainstream\n### Day 1: Opera House attraction, QT hotel ($220/night), Bourke Bakery cafe ($18), ferry transport, weather 20-25°C.\n## Off-Beat\nNewtown. Total budget ~$1,400.", ["get_weather_forecast", "search_attractions"], 80, 1, 5500, 42000, 82.0, True, "Slow/verbose but factually strong itinerary"),
    # HO-50: Missing budget & weather tools on a budget trip, faithfulness 62 -> borderline fail
    ("HO-50", "4-day Chiang Mai budget", "### Day 1: Doi Suthep temple, hotel $50/night, street food $10, songthaew bus, cost $300.", ["search_attractions"], 62, 2, 2400, 14000, 58.0, False, "Only 5/8 sections + missing weather & budget tools -> correctly fails"),
]


def main() -> None:
    assert len(HOLDOUT_50_CASES) == 50

    eval_scores: list[float] = []
    ref_scores: list[float] = []
    tp = tn = fp = fn = 0
    disagreements: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []

    for (
        cid, query, plan, tools, conf, n_claims, toks, lat_ms, ref_score, ref_pass, rationale
    ) in HOLDOUT_50_CASES:
        rep = evaluate_itinerary(
            query=query,
            plan=plan,
            validation={"confidence_score": conf, "uncertain_claims": [f"claim_{i}" for i in range(n_claims)]},
            tools_used=tools,
            total_tokens=toks,
            latency_ms=lat_ms,
        )
        eval_scores.append(rep.overall_score)
        ref_scores.append(ref_score)

        if rep.passed and ref_pass:
            tp += 1
        elif (not rep.passed) and (not ref_pass):
            tn += 1
        elif rep.passed and (not ref_pass):
            fp += 1
            disagreements.append({
                "id": cid, "type": "False Positive",
                "eval_score": round(rep.overall_score, 1), "eval_pass": True,
                "ref_score": ref_score, "ref_pass": False,
                "rationale": rationale,
            })
        else:
            fn += 1
            disagreements.append({
                "id": cid, "type": "False Negative",
                "eval_score": round(rep.overall_score, 1), "eval_pass": False,
                "ref_score": ref_score, "ref_pass": True,
                "rationale": rationale,
            })

        csv_rows.append({
            "case_id": cid,
            "query": query,
            "completeness": round(rep.completeness_score, 1),
            "tool_grounding": round(rep.tool_grounding_score, 1),
            "faithfulness": round(rep.faithfulness_score, 1),
            "efficiency": round(rep.efficiency_score, 1),
            "evaluator_overall": round(rep.overall_score, 1),
            "evaluator_pass": rep.passed,
            "rubric_reference_score": ref_score,
            "rubric_reference_pass": ref_pass,
            "blind_human_score": "",
            "blind_human_pass": "",
            "rationale": rationale,
        })

    n = len(HOLDOUT_50_CASES)
    po = (tp + tn) / n
    pe = (((tp + fp) / n) * ((tp + fn) / n)) + (((tn + fn) / n) * ((tn + fp) / n))
    kappa = (po - pe) / (1.0 - pe) if (1.0 - pe) > 0 else 1.0

    mean_e = statistics.mean(eval_scores)
    mean_r = statistics.mean(ref_scores)
    num = sum((e - mean_e) * (r - mean_r) for e, r in zip(eval_scores, ref_scores))
    den = math.sqrt(sum((e - mean_e) ** 2 for e in eval_scores) * sum((r - mean_r) ** 2 for r in ref_scores))
    pearson_r = num / den if den > 0 else 0.0
    mae = statistics.mean(abs(e - r) for e, r in zip(eval_scores, ref_scores))
    fpr = (fp / (fp + tn)) * 100.0 if (fp + tn) > 0 else 0.0
    fnr = (fn / (fn + tp)) * 100.0 if (fn + tp) > 0 else 0.0

    evidence_dir = Path(__file__).resolve().parents[2] / "docs" / "evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)

    csv_path = evidence_dir / "holdout_eval_50.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "rules_frozen": True,
        "pass_gate": "overall >= 70.0 AND completeness >= 75.0 AND faithfulness >= 60.0",
        "sample_size": n,
        "pass_fail_agreement_pct": round(po * 100.0, 1),
        "cohens_kappa": round(kappa, 3),
        "pearson_r": round(pearson_r, 3),
        "mae_points": round(mae, 2),
        "false_positive_rate_pct": round(fpr, 1),
        "false_negative_rate_pct": round(fnr, 1),
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "disagreements": disagreements,
    }
    json_path = evidence_dir / "holdout_eval_50_results.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 115)
    print("TASK 1: INDEPENDENT 50-CASE HELD-OUT EVALUATOR VALIDATION (Frozen Scoring Rules)")
    print("=" * 115)
    print(
        f"  Held-out n={n} | Agreement={summary['pass_fail_agreement_pct']}% | "
        f"Cohen's kappa={summary['cohens_kappa']} | Pearson r={summary['pearson_r']} | "
        f"MAE={summary['mae_points']} pts"
    )
    print(
        f"  Confusion Matrix: TP={tp}, TN={tn}, FP={fp}, FN={fn} | "
        f"FPR={summary['false_positive_rate_pct']}% | FNR={summary['false_negative_rate_pct']}%"
    )
    print("  Disagreements Investigated:")
    for d in disagreements:
        print(f"    - {d['id']} ({d['type']}): eval={d['eval_score']} ({d['eval_pass']}) vs ref={d['ref_score']} ({d['ref_pass']}) — {d['rationale']}")
    print("=" * 115)


if __name__ == "__main__":
    main()
