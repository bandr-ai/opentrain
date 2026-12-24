"""OpenTrain's instructions for an engine with no system-prompt flag (Codex, Cursor): its thread is told them in a
turn's prompt. Claude Code gets the system prompt with every turn instead."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from opentrain.kernel.context import system_prompt, system_tail

if TYPE_CHECKING:
    from opentrain.kernel.loop import Runner

AGAIN_AFTER = 40_000
"""Bytes of prompts sent to a thread before the whole instructions open a turn again. When Codex compacts a
thread it keeps only the newest user messages (20,000 tokens, counted at 4 bytes each, in CLI 0.179's
``codex-rs/core/src/compact.rs``), and the instructions are in one: sent once, a long chat loses them. The newest
copy (about 25,000 bytes) and what followed it stay within that budget."""


def opened(runner: Runner, sid: str, agent: Any, engine: str, thread: str | None, prompt: str,
           notes: list[str]) -> tuple[str, dict[str, Any]]:
    """The turn's prompt with what the thread has to be told first, and the record of that, to keep in the chat's
    metadata once the turn was read (never before: a turn stopped early leaves nothing in the thread).

    The whole instructions open a thread's first turn, and one again after ``AGAIN_AFTER`` bytes or when there
    is no count (a thread from before it was kept). In between, only what was switched since (autonomy and its time
    limit) does; with no record of what the thread was last told, that is the state as it is now."""
    from opentrain.kernel import autonomy

    meta = runner.project.session(sid).get("metadata") or {}
    tail, since = system_tail(runner.project, sid), meta.get(f"{engine}_since")
    if not thread or since is None or since >= AGAIN_AFTER:
        off = f"\n\n{autonomy.OFF}" if thread and not tail else ""  # an earlier turn may say it is on
        prompt = f"{system_prompt(runner.project, agent, notes, sid)}{off}\n\n---\n\n{prompt}"
        since = 0
    else:
        if tail != meta.get(f"{engine}_tail"):
            prompt = f"{tail or autonomy.OFF}\n\n---\n\n{prompt}"
            runner.store.update("session", sid, {"metadata": {f"{engine}_tail": None}})  # not known until it is read
        since += len(prompt.encode())
    return prompt, {f"{engine}_tail": tail, f"{engine}_since": since}
