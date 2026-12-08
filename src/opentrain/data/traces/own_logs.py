"""OpenTrain's own runs in a person's agent history: not their work, so never read as data.

OpenTrain calls ``claude -p`` for graders and commit rewrites, and its agent chats can run through Claude
Code or Codex. Those land in the same history folders as the person's sessions. They are recognised by
what OpenTrain itself sends (the prompts below are the openings of its own prompts) and by its tools (an
MCP server named ``opentrain``), never by a loose substring.
"""

from __future__ import annotations

OWN_PROMPTS = (
    "You are grading one answer",  # graders.py: the judge's prompt
    "Commit message:",  # history.py: the body sent to rewrite a commit into a request
)
OWN_TOOL_PREFIX = ("mcp__opentrain__",)


def own_prompt(first: str | None) -> bool:
    return (first or "").lstrip().startswith(OWN_PROMPTS)


def own_tool(name: str | None) -> bool:
    return (name or "").startswith(OWN_TOOL_PREFIX)
