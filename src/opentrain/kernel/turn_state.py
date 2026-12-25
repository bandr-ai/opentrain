"""The live state of a chat, given to the model with the message that starts each turn.

What changes from minute to minute (the time, what this chat's work has spent, what is running, where the plan
stands) goes at the end of the newest user message, never in the system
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
    """One line: the time (UTC), what the chat's work has spent, its running jobs and its plan. Empty when nothing
    can be read (a broken Trainfile must not stop the turn). A timed autonomous run is not shown the time: it
    keeps experimenting and OpenTrain ends it (``autonomy.timed``)."""
    try:
        from opentrain.kernel import autonomy

        clock = not autonomy.timed(project, sid)
    except Exception:  # noqa: BLE001
        clock = True
    parts = [f"{MARK}: {time.strftime('%Y-%m-%d %H:%M', time.gmtime())} UTC" if clock else f"{MARK}: state"]
    try:
        from opentrain.kernel.spend import spend_text

        parts.append(spend_text(project, sid))
    except Exception:  # noqa: BLE001 - the state line is a help, never a reason to fail a turn
        pass
    parts += limits_left(project, sid)
    try:
        from opentrain.kernel import autonomy

        # a job's result came after their Stop; only a run with a time limit is held by it
        if (project.session(sid).get("metadata") or {}).get("auto_held") and autonomy.timed(project, sid):
            parts.append("the person stopped this run: it is held until they write")
    except KeyError:
        pass
    try:
        from opentrain.kernel import idle

        if note := idle.status(project, sid):
            parts.append(note)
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
            more = f"; and {len(jobs) - 5} more (`status`)" if len(jobs) > 5 else ""
            parts.append("running: " + "; ".join(running) + more)
        else:
            parts.append("nothing running")
    except Exception:  # noqa: BLE001
        pass
    try:
        from opentrain.kernel.plan import show

        p = show(project, sid)
        if p:
            at = p["progress"]
            unseen = sum(1 for s in p["steps"] if s.get("verified") is False and not s.get("of") and not s.get("skipped"))
            state = "approved" if p.get("approved") else "waiting for approval"
            parts.append(f"plan {state}, {at['done']} of {at['steps']} steps done"
                         + (f" ({unseen} more ended unverified)" if unseen else "")
                         + f", estimated ${p.get('estimate_usd') or 0:.2f}"
                         + (" (some steps not priced yet)" if p.get("unpriced") else ""))
            from opentrain.kernel.plan import unfiled

            if lost := unfiled(project, sid):
                parts.append("on no plan step yet, put each on its own with `plan file`: " + "; ".join(
                    f"{j['title'][:60]} ({j['job_id']}, could be {' or '.join(j['fits'])})" for j in lost[:3]))
    except Exception:  # noqa: BLE001
        pass
    try:
        from opentrain.kernel import worklist

        if w := worklist.shown(project, sid):
            parts.append(f"work list {w['open']} of {len(w['items'])} items without an outcome")
    except Exception:  # noqa: BLE001
        pass
    return ", ".join(parts) + "]"


def limits_left(project: Any, sid: str) -> list[str]:
    """Money left under a spend limit the person set, only when there is one: with no limit nothing is said
    (there is no default cap). A timed run's time left is never said: OpenTrain, not the agent, ends it when
    the time is up (``autonomy.timed``)."""
    out: list[str] = []
    try:
        from opentrain.kernel.spend import chat_run_id, limit, room

        run_id = chat_run_id(project, sid)
        cap = limit(project.state, run_id)
        if cap is not None:
            out.append(f"${room(project.state, run_id) or 0:.2f} left of the ${cap:.2f} spend limit the person set")
    except Exception:  # noqa: BLE001
        pass
    return out


SEEN_AS_USER =("user", "synthetic", "compaction")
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
