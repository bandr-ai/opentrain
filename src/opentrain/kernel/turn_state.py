"""The live state of a chat, given to the model with the message that starts each turn.

What changes from minute to minute (the time, the budget left, what the agent's own model has spent against its
cap, what is running, where the plan stands) goes at the end of the newest user message, never in the system
prompt: the system prompt starts every request, and a value that changes there makes the provider read the whole
conversation again instead of from cache. The line is computed once per turn and stored on that message, where it
stays: later turns add their own line to their own message and never rewrite an earlier one, so the history
before the new message is the same bytes every time and is read from cache. The line is the only source the agent
needs for these facts, so it never asks the person, or calls a tool, to learn them.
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
        from opentrain.kernel.budget import budget_left

        tf = trainfile.for_project(project.directory)
        parts.append(f"budget ${budget_left(project, sid):.2f} left of {tf.budget.describe()}")
    except Exception:  # noqa: BLE001 - the state line is a help, never a reason to fail a turn
        pass
    try:
        from opentrain.kernel import agent_cap

        parts.append(agent_cap.status(project, sid))
    except Exception:  # noqa: BLE001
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


SEEN_AS_USER = ("user", "synthetic", "compaction")
"""Stored message roles the model reads as a user message."""


def pin(project: Any, sid: str, line: str) -> None:
    """Store ``line`` on the chat's newest message the model reads as a user message, unless that message
    already has one (a turn that started without a new message keeps the line it was given)."""
    if not line:
        return
    newest = next((m for m in project.store.find("message", session_id=sid, newest_first=True)
                   if m.get("role") in SEEN_AS_USER), None)
    if newest is not None and not newest.get("state"):
        project.store.update("message", newest["id"], {"state": line})
