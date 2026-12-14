"""Limits on the agent's own model: what a chat may spend on it, and how long it may go on without progress.

The Trainfile budget covers the work (training, GPUs, the calls jobs make), not the model the person chats
with (see ``kernel/budget.py``). Without a limit of its own, a chat woken again and again by its jobs, or nudged
on in autonomous mode, could spend on its own model without end. Two limits, both shown to the agent in every
turn's state line so it can plan around them; the stops are a backstop:

- **Spend cap.** What a chat (with its subagents) has spent on its own model, against
  ``OPENTRAIN_AGENT_USD_CAP``, else ``agent_usd_cap`` in ``opentrain.jsonc``, else the larger of $50 and the
  Trainfile budget. ``0`` or ``off`` means no cap. Turns stop at the cap until it is raised. Calls billed to the
  person's own subscription (Claude Code or Codex under their login) cost nothing here.
- **No progress.** Turns that started without the person (a job's result, a reminder) and changed nothing: no
  job started, no completed call that changes state (a file, the plan, data or a grader, a recipe, a version
  promoted, registered or put live, a comparison: ``Runner.PROGRESS_TOOLS``), no plan change. After ``IDLE_TURNS`` of them in a row the chat waits for the
  person; anything they write starts it again.
"""

from __future__ import annotations

import os
from typing import Any

DEFAULT_CAP = 50.0
"""The cap when none is set (or the Trainfile budget, when that is larger): many hours of a busy chat."""

IDLE_TURNS = 8
"""Turns in a row that started without the person and changed nothing before the chat waits for them."""


def cap(project: Any) -> float | None:
    """Dollars a chat may spend on its own model, or None for no cap."""
    raw: Any = os.environ.get("OPENTRAIN_AGENT_USD_CAP")
    if raw is None:
        try:
            from opentrain.kernel import config

            raw = config.load(project.directory).get("agent_usd_cap")
        except Exception:  # noqa: BLE001 - a broken config falls back to the default
            raw = None
    if raw is None:
        try:
            from opentrain.kernel import trainfile

            return max(DEFAULT_CAP, trainfile.for_project(project.directory).budget.dollars or 0.0)
        except Exception:  # noqa: BLE001
            return DEFAULT_CAP
    if str(raw).strip().lower() in ("", "0", "off", "none"):
        return None
    try:
        return max(0.0, float(str(raw).strip().lstrip("$")))
    except ValueError:
        return DEFAULT_CAP


def spent(project: Any, sid: str) -> float:
    """What the chat and its subagents have spent on their own model."""
    from opentrain.kernel.plan import root_session

    root = root_session(project, sid)
    return round(sum(float(s.get("cost") or 0.0) for s in project.sessions(include_children=True)
                     if s["id"] == root or s.get("parent_id") == root), 6)


def over(project: Any, sid: str) -> str | None:
    """Why the chat may not call its model now (the cap reached, with the numbers), or None."""
    limit = cap(project)
    if limit is None:
        return None
    used = spent(project, sid)
    if used < limit:
        return None
    return (f"Stopped: this chat has spent ${used:.2f} on the agent's own model, which reaches its cap of "
            f"${limit:.2f}. Jobs already running go on. To carry on, raise the cap (agent_usd_cap in "
            "opentrain.jsonc, or OPENTRAIN_AGENT_USD_CAP; 0 removes it) and write to the agent.")


def idle_turns(project: Any, sid: str) -> int:
    try:
        return int((project.session(sid).get("metadata") or {}).get("idle_turns") or 0)
    except KeyError:
        return 0


def status(project: Any, sid: str) -> str:
    """The limits as the state line shows them: spend against the cap, and turns without progress."""
    limit = cap(project)
    used = spent(project, sid)
    out = f"agent model ${used:.2f} spent of a ${limit:.2f} cap" if limit is not None else \
        f"agent model ${used:.2f} spent (no cap)"
    idle = idle_turns(project, sid)
    if idle:
        out += (f", {idle} of {IDLE_TURNS} turns in a row started without the person and changed nothing "
                "(at the limit the chat waits for them)")
    return out


def stalled_note(n: int) -> str:
    return (f"Stopped: the last {n} turns started without you (job results, reminders) and none of them started a "
            "job, wrote a file or changed the plan, so the agent is waiting for you instead of spending on its own "
            "model. Jobs already running go on. Write to it to carry on.")
