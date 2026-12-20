from __future__ import annotations

import re
from typing import Any

from langchain_core.messages import ToolMessage

_BOILERPLATE_LINE_RE = re.compile(
    r"^\s*(Google\s+place\s+ID|Phone|Website|URL|International\s+Phone)\s*:",
    re.IGNORECASE,
)


def compact_whitespace(text: str) -> str:
    """Collapse excessive whitespace and blank lines without removing factual content."""
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    non_empty = [line for line in lines if line]
    return "\n".join(non_empty)


def compact_google_places(raw: str, max_chars: int = 600) -> str:
    """
    Strip non-essential metadata (place IDs, phone numbers, URLs) from Google Places
    results while preserving place names, addresses/areas, and ratings.
    """
    if not raw:
        return ""
    kept: list[str] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or _BOILERPLATE_LINE_RE.match(stripped):
            continue
        kept.append(re.sub(r"[ \t]+", " ", stripped))
    compacted = "\n".join(kept)
    if len(compacted) > max_chars:
        return compacted[: max_chars - 3].rstrip() + "..."
    return compacted


def compact_tavily_result(result: Any, max_chars: int = 650) -> str:
    """
    Extract only factual content (answer + concise title/snippet bullets) from
    TavilySearch output, stripping raw dict syntax, URLs, scores, and request metadata.
    """
    if isinstance(result, dict):
        parts: list[str] = []
        answer = result.get("answer")
        if answer and isinstance(answer, str):
            parts.append(f"Summary: {compact_whitespace(answer)}")
        for item in (result.get("results") or [])[:3]:
            if not isinstance(item, dict):
                continue
            title = str(item.get("title", "")).strip()
            snippet = compact_whitespace(str(item.get("content", "")))[:220]
            if snippet:
                parts.append(f"- {title}: {snippet}" if title else f"- {snippet}")
        text = "\n".join(parts) if parts else str(result)
    elif hasattr(result, "content"):
        text = compact_whitespace(str(result.content))
    else:
        text = compact_whitespace(str(result))

    if len(text) > max_chars:
        return text[: max_chars - 3].rstrip() + "..."
    return text


def compact_message_history(
    messages: list[Any],
    keep_recent_tool_messages: int = 4,
    older_tool_char_cap: int = 320,
) -> list[Any]:
    """
    Reduce ReAct context bloat across multi-turn tool loops without dropping
    user intent or recent tool facts:
      1. Deduplicate identical repeated ToolMessage payloads.
      2. Compact older ToolMessages beyond the most recent `keep_recent_tool_messages`.
    """
    tool_indices = [
        i for i, m in enumerate(messages) if isinstance(m, ToolMessage)
    ]
    recent_set = set(tool_indices[-keep_recent_tool_messages:]) if keep_recent_tool_messages > 0 else set()

    seen_payloads: set[str] = set()
    compacted: list[Any] = []

    for idx, msg in enumerate(messages):
        if not isinstance(msg, ToolMessage):
            compacted.append(msg)
            continue

        content_str = msg.content if isinstance(msg.content, str) else str(msg.content)
        normalized = compact_whitespace(content_str)

        if normalized in seen_payloads and idx not in recent_set:
            new_content = "[Duplicate tool result omitted; see earlier message.]"
        else:
            seen_payloads.add(normalized)
            if idx not in recent_set and len(normalized) > older_tool_char_cap:
                new_content = normalized[: older_tool_char_cap - 3].rstrip() + "..."
            else:
                new_content = normalized

        if new_content != content_str:
            compacted.append(
                ToolMessage(
                    content=new_content,
                    tool_call_id=msg.tool_call_id,
                    name=getattr(msg, "name", None),
                )
            )
        else:
            compacted.append(msg)

    return compacted
