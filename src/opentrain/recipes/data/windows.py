"""Message-boundary windows; never silently truncate a conversation."""
from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from typing import Any


def split_windows(row: dict[str, Any], max_tokens: int,
                  count: Callable[[dict[str, Any]], int],
                  skipped: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Keep every assistant turn once, together with its results and latest user context.

    An indivisible oversized unit (one turn and its results that cannot fit even alone) is never
    handed to a renderer that would cut off its ending. Without ``skipped`` it is refused; with it,
    the unit is left out whole and recorded there, so the caller can report it and train the rest.

    A window that stops before the conversation's real end, mid-request, gets no loss on its last assistant turn
    (it stays as context): trained on, the model would learn to stop where a window happened to be cut, not where
    the work was done. That turn opens the next window and trains there.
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
            if skipped is None:
                raise ValueError(f"one message (or a tool call with its result) is longer than max_tokens={max_tokens}; "
                                 "raise max_tokens or shorten that message; nothing was truncated")
            unit = units[start]
            if unit[0]["role"] == "user":
                latest_user = unit[0]
            skipped.append({"trace": (row.get("meta") or {}).get("trace"), "role": unit[0]["role"],
                            "tokens": count(window(start + 1))})
            start += 1
            continue
        result = window(low)
        after = low
        # Cut here by length, not the end: its last turn must not teach stopping, unless the person speaks next
        # (the turn really was the last before them). A masked turn opens the next window, where it trains, so
        # every assistant turn trains once; a window holding that one turn alone trains it, or it never would.
        if low < len(units) and units[low][0]["role"] != "user" and low - 1 > start:
            msgs = result["messages"]
            last = max(i for i, m in enumerate(msgs) if m["role"] != "tool")
            if msgs[last]["role"] == "assistant":
                msgs[last] = {**msgs[last], "train": False}
                after = low - 1
        if any(m["role"] == "assistant" and m.get("train", True) for m in result["messages"]):
            out.append(result)
        for unit in units[start:after]:
            if unit[0]["role"] == "user":
                latest_user = unit[0]
        start = after
    return out
