"""Switches for changes to what the agent is sent that need an A/B test before they become the default.

Each is read from the environment of the server (so one process is one arm) and is off unless set. A chat records
the switches that were on for each of its turns (``flags`` on the turn's message), so a token report can split
chats by arm. docs/token-efficiency/FINDINGS.md has what each one is expected to save and how to test it.

- ``OPENTRAIN_CC_COMPACT_WINDOW``: tokens (at least 100000). Claude Code compacts the chat when its context nears
  this, instead of near the model's 1M window (it never compacted in the measured chats; contexts reached 350k
  tokens and every request re-read them). OpenTrain's own engine already compacts by 150k.
- ``OPENTRAIN_TOOL_INLINE_CHARS``: characters of a tool result shown inline (default 30000); the rest is saved
  to a file the agent can read (kernel/tool.py).
- ``OPENTRAIN_COMPACT_JSON=1``: structured tool results as compact JSON, not indented.
- ``OPENTRAIN_LEAN_PLAN=1``: `plan set` and `plan show` leave out the history of earlier approved revisions
  (a count and the last one's revision stay); the store and the Plan page keep them all.
- ``OPENTRAIN_READ_LINE_NUMBERS=sparse``: `read` numbers every 10th line (and the first) instead of every line.
- ``OPENTRAIN_CC_TOOL_SEARCH=1``: Claude Code defers OpenTrain's tool schemas and loads them by search
  (``ENABLE_TOOL_SEARCH``); names stay in context.
- ``OPENTRAIN_PROMPT=lean``: the train agent's system prompt with the edits in docs/token-efficiency/prompt-diff.md.
"""

from __future__ import annotations

import os

NAMES = ("OPENTRAIN_CC_COMPACT_WINDOW", "OPENTRAIN_TOOL_INLINE_CHARS", "OPENTRAIN_COMPACT_JSON", "OPENTRAIN_LEAN_PLAN",
         "OPENTRAIN_READ_LINE_NUMBERS", "OPENTRAIN_CC_TOOL_SEARCH", "OPENTRAIN_PROMPT")


def value(name: str) -> str:
    return (os.environ.get(name) or "").strip()


def on(name: str) -> bool:
    return value(name).lower() in ("1", "true", "yes", "on")


def number(name: str, default: int, least: int = 1) -> int:
    try:
        n = int(value(name).lower().replace("k", "000"))
    except ValueError:
        return default
    return n if n >= least else default


def active() -> dict[str, str]:
    """The switches set in this process, for the record of a turn."""
    return {n: value(n) for n in NAMES if value(n)}
