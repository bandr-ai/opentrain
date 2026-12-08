"""The live state of a chat, given to the model with the person's latest message.

What changes from minute to minute (the time, the budget left, what is running, where the plan stands) goes
at the end of the newest user message, never in the system prompt: the system prompt starts every request,
and a value that changes there makes the provider read the whole conversation again instead of from cache.
The line is computed once per turn and is the only source the agent needs for these facts, so it never asks
the person, or calls a tool, to learn them.
"""

from __future__ import annotations

import time
from typing import Any

MARK = "[Now"


def turn_state(project: Any, sid: str) -> str:
    """One line: the time (UTC), the budget left, the chat's running jobs and its plan. Empty when nothing
    can be read (a broken Trainfile must not stop the turn)."""
    parts = [f"{MARK}: {time.strftime('%Y-%m-%d %H:%M', time.gmtime())} UTC"]
    try:
        from opentrain.kernel import trainfile
        from opentrain.kernel.budget import Ledger

        tf = trainfile.for_project(project.directory)
        ledger = Ledger(project.state, tf.budget)
        parts.append(f"budget ${ledger.remaining():.2f} left of {tf.budget.describe()}")
    except Exception:  # noqa: BLE001 - the state line is a help, never a reason to fail a turn
        pass
    try:
        jobs = project.services["jobs"].list(sid, active=True)
        if jobs:
            now = time.time()
            running = []
            for j in jobs[:5]:
                started = (j.get("time") or {}).get("started") or now
                running.append(f"{j.get('title') or j.get('kind')} ({j.get('id')}, {int((now - started) // 60)} min)")
            parts.append("running: " + "; ".join(running))
        else:
            parts.append("nothing running")
    except Exception:  # noqa: BLE001
        pass
    try:
        from opentrain.kernel.plan import show

        p = show(project, sid)
        if p:
            steps = [s for s in p["steps"] if not s.get("skipped")]
            done = sum(1 for s in steps if s.get("state") == "succeeded")
            state = "approved" if p.get("approved") else "waiting for approval"
            parts.append(f"plan {state}, {done} of {len(steps)} steps done, ${p.get('spent_usd', 0):.2f} spent")
    except Exception:  # noqa: BLE001
        pass
    return ", ".join(parts) + "]"


def user_turns(history: list[dict[str, Any]]) -> int:
    """How many user messages ``history`` holds: where a turn's state line is pinned."""
    return sum(1 for m in history if m.get("role") == "user")


def with_turn_state(history: list[dict[str, Any]], line: str, nth: int | None = None) -> list[dict[str, Any]]:
    """``history`` with ``line`` added to its ``nth`` user message (1-based; default the newest), as a copy:
    the stored chat is unchanged. Pinning it to the message that started the turn keeps it in one place
    when the person writes again mid-turn, so the cached prefix holds."""
    if not line:
        return history
    seen, n = 0, user_turns(history)
    target = min(nth or n, n)  # after a compaction the turn's message may be gone: then the newest
    for i, m in enumerate(history):
        if m.get("role") != "user":
            continue
        seen += 1
        if seen == target and isinstance(m.get("content"), list):
            out = list(history)
            out[i] = {**m, "content": [*m["content"], {"type": "text", "text": line}]}
            return out
    return history
