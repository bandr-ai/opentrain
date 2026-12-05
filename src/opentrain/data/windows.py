"""Message-boundary windows; never silently truncate a conversation."""
from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from typing import Any


def split_windows(row: dict[str, Any], max_tokens: int,
                  count: Callable[[dict[str, Any]], int]) -> list[dict[str, Any]]:
    """Keep every assistant turn once, together with its results and latest user context.

    An indivisible oversized unit is refused so the caller can fix it explicitly. It must never
    be handed to a renderer that would silently cut off its ending.
    """
    messages = row["messages"]
    system = [m for m in messages if m["role"] == "system"]
    units: list[list[dict[str, Any]]] = []
    for m in messages:
        if m["role"] == "system":
            continue
        if m["role"] == "tool":
            if not units or units[-1][0]["role"] != "assistant":
                raise ValueError("tool result without an adjacent assistant call")
            units[-1].append(m)
        else:
            units.append([m])
    out = []
    latest_user = None
    start = 0
    while start < len(units):
        prefix = list(system)
        if latest_user is not None and units[start][0]["role"] != "user":
            context = deepcopy(latest_user)
            context["train"] = False
            prefix.append(context)

        def window(end, prefix=prefix, start=start):
            return {**row, "messages": prefix + [m for unit in units[start:end] for m in unit]}

        # Maximal consecutive window, with exact counts and logarithmically many renders.
        low, high = start, len(units)
        while low < high:
            mid = (low + high + 1) // 2
            if count(window(mid)) <= max_tokens:
                low = mid
            else:
                high = mid - 1
        if low == start:
            raise ValueError(f"one message/tool unit exceeds max_tokens={max_tokens}; "
                             "raise max_tokens or explicitly shorten the source; no tokens were truncated")
        result = window(low)
        if any(m["role"] == "assistant" and m.get("train", True) for m in result["messages"]):
            out.append(result)
        for unit in units[start:low]:
            if unit[0]["role"] == "user":
                latest_user = unit[0]
        start = low
    return out
