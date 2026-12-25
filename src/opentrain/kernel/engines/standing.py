"""OpenTrain's instructions for an engine with no system-prompt flag (Codex, Cursor): its thread is told them in a
turn's prompt. Claude Code gets the system prompt with every turn instead."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from opentrain.kernel.context import system_prompt, system_tail

if TYPE_CHECKING:
    from opentrain.kernel.loop import Runner

KEPT = 72_000
"""Bytes of a thread's newest prompts that must still hold the whole instructions. When Codex compacts a thread it
keeps only the newest user messages (20,000 tokens, counted at 4 bytes each, in CLI 0.179's
``codex-rs/core/src/compact.rs``; the rest is room for its own lines), and the instructions are in one: sent once, a
long chat loses them. A single prompt larger than this carries them itself, at its start."""


def opened(runner: Runner, sid: str, agent: Any, engine: str, thread: str | None, prompt: str,
           notes: list[str]) -> tuple[str, dict[str, Any]]:
    """The turn's prompt with what the thread has to be told first, and the record of that, to keep in the chat's
    metadata once the turn was read (never before: a turn stopped early leaves nothing in the thread).

    The whole instructions open a thread's first turn, and one again when this prompt would push the last copy out of
    ``KEPT``, or when there is no count (a thread from before it was kept). In between, only what was switched since
    (autonomy and its time limit) does; with no record of what the thread was last told, that is the state as it is
    now."""
    from opentrain.kernel import autonomy

    meta = runner.project.session(sid).get("metadata") or {}
    tail, since = system_tail(runner.project, sid), meta.get(f"{engine}_since")
    told = f"{system_prompt(runner.project, agent, notes, sid)}\n\n---\n\n"
    switched = f"{tail or autonomy.OFF}\n\n---\n\n" if thread and tail != meta.get(f"{engine}_tail") else ""
    if switched:
        runner.store.update("session", sid, {"metadata": {f"{engine}_tail": None}})  # not known until it is read
    size = len((switched + prompt).encode())
    # instructions near the budget on their own (long project files) are still not sent with every turn
    if not thread or since is None or since + size > max(KEPT - len(told.encode()), KEPT // 4):
        # an earlier turn may say autonomy is on: off is said, on is in the instructions
        off = f"{autonomy.OFF}\n\n---\n\n" if thread and not tail else ""
        return told + off + prompt, {f"{engine}_tail": tail, f"{engine}_since": len((off + prompt).encode())}
    # counted before the turn runs: one that fails before an answer (a usage limit) may still be in the thread
    runner.store.update("session", sid, {"metadata": {f"{engine}_since": since + size}})
    return switched + prompt, {f"{engine}_tail": tail, f"{engine}_since": since + size}
