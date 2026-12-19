from __future__ import annotations

import re
from datetime import date, datetime, timedelta, timezone


def _escape_ics(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace(";", "\\;")
        .replace(",", "\\,")
        .replace("\n", "\\n")
    )


def generate_ics_calendar(
    trip_id: str,
    title: str,
    markdown_plan: str,
    start_date: date | None = None,
) -> str:
    """
    Convert a Markdown travel itinerary into an RFC 5545 iCalendar (.ics) file
    so users can import day-by-day plans directly into Google or Apple Calendar.
    """
    base_date = start_date or (date.today() + timedelta(days=7))
    now_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    # Extract Day sections (e.g. "### Day 1: Arrival..." or "**Day 1**")
    day_matches = list(
        re.finditer(r"(?im)^(?:#{1,4}\s*|\*\*)?Day\s+(\d+)\s*[:\-–]?\s*(.*)$", markdown_plan)
    )

    events: list[str] = []
    if day_matches:
        for idx, match in enumerate(day_matches):
            day_num = int(match.group(1))
            heading = match.group(2).strip().strip("*") or f"Day {day_num} Itinerary"
            body_start = match.end()
            body_end = day_matches[idx + 1].start() if idx + 1 < len(day_matches) else len(markdown_plan)
            snippet = markdown_plan[body_start:body_end].strip()[:800]

            event_day = base_date + timedelta(days=max(0, day_num - 1))
            next_day = event_day + timedelta(days=1)
            events.append(
                "\r\n".join(
                    [
                        "BEGIN:VEVENT",
                        f"UID:{trip_id}-day-{day_num}@travel-made-easy",
                        f"DTSTAMP:{now_stamp}",
                        f"DTSTART;VALUE=DATE:{event_day.strftime('%Y%m%d')}",
                        f"DTEND;VALUE=DATE:{next_day.strftime('%Y%m%d')}",
                        f"SUMMARY:{_escape_ics(f'{title} - Day {day_num}: {heading}')}",
                        f"DESCRIPTION:{_escape_ics(snippet)}",
                        "END:VEVENT",
                    ]
                )
            )
    else:
        next_day = base_date + timedelta(days=1)
        events.append(
            "\r\n".join(
                [
                    "BEGIN:VEVENT",
                    f"UID:{trip_id}-overview@travel-made-easy",
                    f"DTSTAMP:{now_stamp}",
                    f"DTSTART;VALUE=DATE:{base_date.strftime('%Y%m%d')}",
                    f"DTEND;VALUE=DATE:{next_day.strftime('%Y%m%d')}",
                    f"SUMMARY:{_escape_ics(title)}",
                    f"DESCRIPTION:{_escape_ics(markdown_plan[:1000])}",
                    "END:VEVENT",
                ]
            )
        )

    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//Travel-Made-Easy//AI Travel Planner//EN",
        "CALSCALE:GREGORIAN",
        *events,
        "END:VCALENDAR",
        "",
    ]
    return "\r\n".join(lines)
