"""The no-progress limit: how long a chat may go on without the person when nothing changes.

Turns that started without the person (a reminder, a job's warning) and changed nothing: no job started or
ended, no completed call that changes state (a file, the plan, data or a grader, a recipe, a version promoted,
registered or put live, a comparison: ``Tool.changes_state``), no plan change. After ``IDLE_TURNS`` of them in a
row the chat waits for the person; anything they write starts it again. A job's result is progress: its turn
always runs and starts the count again. Shown to the agent in every turn's state line so it can plan around it.
"""

from __future__ import annotations

from typing import Any

IDLE_TURNS = 8
"""Turns in a row that started without the person and changed nothing before the chat waits for them."""


def idle_turns(project: Any, sid: str) -> int:
    try:
        return int((project.session(sid).get("metadata") or {}).get("idle_turns") or 0)
    except KeyError:
        return 0


def status(project: Any, sid: str) -> str:
    """The limit as the state line shows it: empty until a turn without progress has happened."""
    from opentrain.kernel import autonomy

    idle = idle_turns(project, sid)
    if not idle or autonomy.timed(project, sid):  # a timed run waits for nobody: it is woken again after a pause
        return ""
    return (f"{idle} of {IDLE_TURNS} turns in a row started without the person and changed nothing "
            "(at the limit the chat waits for them)")


def stalled_note(n: int) -> str:
    return (f"Stopped: the last {n} turns started without you (reminders, job warnings) and none of them started a "
            "job, wrote a file or changed the plan, so the agent is waiting for you. Jobs already running go on, "
            "and the agent is woken when one ends. Write to it to carry on.")
