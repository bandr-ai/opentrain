"""Grok (xAI's ``grok`` CLI): ``$GROK_HOME/sessions/<encoded cwd>/<session id>/`` (``$GROK_HOME``
defaults to ``~/.grok``).

``summary.json`` holds the folder, git branch and commit, and model. ``updates.jsonl`` is the
conversation log: ACP ``session/update`` notifications, one per line, whose ``update.sessionUpdate``
is ``user_message_chunk``, ``agent_message_chunk``, ``agent_thought_chunk`` (dropped), ``tool_call``
(``toolCallId``, ``rawInput``, the tool's name in ``_meta["x.ai/tool"]``), ``tool_call_update``
(later ``rawInput``; then ``status``, ``content``, ``rawOutput``) or ``turn_completed``.

One message can arrive as several user chunks with the same ``promptIndex``: a wrapper app such as
T3 Code sends its own instructions around the person's words. A shell call's ``rawOutput`` has the
output as a list of byte values, the exit code and the folder the command started in.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any

from opentrain.data.traces import Step, ToolUse, Trace
from opentrain.data.traces.readers._util import (
    Source,
    env_dir,
    existing,
    finish,
    home,
    iter_jsonl,
    load_json,
    parse_ts,
    text_of,
    tool_args,
)
from opentrain.data.traces.readers.claude_code import NOT_HUMAN

NAME = "grok"


def roots() -> list[Path]:
    return existing([env_dir("GROK_HOME", home() / ".grok") / "sessions"])


def discover() -> list[str]:
    return [str(p) for root in roots() for p in sorted(root.glob("*/*/updates.jsonl"))]


# ---------------------------------------------------------------- the person's words

_WRAPPERS = re.compile(
    r"<(t3_code_instructions|t3_code_orchestration_instructions|runtime_info|pull_request_linking|system-reminder)>"
    r".*?</\1>", re.S)
_REQUEST = re.compile(r"\A\s*<user_request>(.*)</user_request>\s*\Z", re.S)
_INTERJECTION = re.compile(r"<user_query>(.*)</user_query>", re.S)
_FROM_AGENT = re.compile(r"\A\[T3 Code: [^\]]*not the user\.\]")


def _prompt(chunks: list[str], meta: dict) -> tuple[str, str]:
    """``("user", what the person typed)``, or ``("system", text)`` for a notice nobody typed."""
    if meta.get("syntheticPrompt"):
        return "system", "".join(chunks).strip()
    if meta.get("interjection") and (m := _INTERJECTION.search("".join(chunks))):
        chunks = [m.group(1)]
    # each chunk is cleaned on its own, so a wrapper opened in one cannot swallow the words in another
    cleaned = (_WRAPPERS.sub("", c).strip() for c in chunks)
    text = "\n".join(c for c in cleaned if c)
    if m := _REQUEST.match(text):
        text = m.group(1).strip()
    who = "system" if _FROM_AGENT.match(text) or NOT_HUMAN.match(text) else "user"
    return who, text


# ---------------------------------------------------------------- tools

_KINDS = {"spawn_subagent": "task"}


def _output(update: dict) -> tuple[str | None, int | None]:
    """The result as text, and the exit code when the tool ran a command."""
    raw = update.get("rawOutput")
    raw = raw if isinstance(raw, dict) else {}
    code = raw.get("exit_code") if isinstance(raw.get("exit_code"), int) else None
    out = raw.get("output")
    if raw.get("type") == "Bash" and isinstance(out, list):
        try:
            return bytes(out).decode("utf-8", errors="replace"), code
        except (TypeError, ValueError):
            pass
    content = update.get("content")
    if isinstance(content, list):
        text = text_of([c.get("content") for c in content if isinstance(c, dict)])
        if text:
            return text, code
    return (out if isinstance(out, str) else None), code


def _apply(tool: ToolUse, update: dict, at: datetime | None) -> None:
    if isinstance(update.get("rawInput"), dict):
        tool.kind, args = tool_args(tool.name, update["rawInput"], _KINDS.get(tool.name))  # type: ignore[arg-type]
        if isinstance(args.get("target_directory"), str):  # list_dir's folder, under the name every reader uses
            args["path"] = args["target_directory"]
        tool.args = args
    status = update.get("status")
    if status not in ("completed", "failed"):
        return
    tool.output, tool.exit_code = _output(update)
    tool.is_error = status == "failed" or bool(tool.exit_code)
    tool.ended_at = at
    raw = update.get("rawOutput")
    if tool.kind == "shell" and isinstance(raw, dict) and isinstance(raw.get("current_dir"), str):
        tool.args["cwd"] = raw["current_dir"]


# ---------------------------------------------------------------- sessions


def read(loc: str) -> Trace | None:
    path = Path(loc)
    folder = path.parent
    summary: dict[str, Any] = load_json(folder / "summary.json") if (folder / "summary.json").is_file() else {}
    info = summary.get("info") or {}
    trace = Trace(str(info.get("id") or folder.name), NAME, str(path), info.get("cwd"), None, None,
                  git_branch=summary.get("head_branch"))
    for key, name in (("head_commit", "commit"), ("generated_title", "title"), ("parent_session_id", "parent")):
        if summary.get(key):
            trace.extra[name] = summary[key]
    root = folder.parent.parent
    if any(root.glob(f"*/*/subagents/{folder.name}")):
        trace.extra["subagent"] = True

    model = summary.get("current_model_id")
    chunks: list[str] = []  # the message being received
    meta: dict = {}
    sent_at: datetime | None = None
    turn: Step | None = None  # the agent's step being built
    calls: dict[str, ToolUse] = {}

    def flush() -> None:
        if chunks:
            who, text = _prompt(chunks, meta)
            if text:
                trace.steps.append(Step(who, text, at=sent_at))
            chunks.clear()

    def agent(at: datetime | None) -> Step:
        nonlocal turn
        if turn is None:
            turn = Step("agent", at=at, model=model)
            trace.steps.append(turn)
        return turn

    for line in iter_jsonl(path):
        params = line.get("params") or {}
        update = params.get("update") or {}
        kind = update.get("sessionUpdate")
        stamp = params.get("_meta") or {}
        at = parse_ts(stamp.get("agentTimestampMs") or line.get("timestamp"))
        if kind == "user_message_chunk":
            m = update.get("_meta") or {}
            if chunks and (m.get("promptIndex"), m.get("interjection")) != (meta.get("promptIndex"), meta.get("interjection")):
                flush()
            if not chunks:
                meta, sent_at, turn = m, at, None
            model = m.get("modelId") or model
            chunks.append(text_of(update.get("content")))
        elif kind == "agent_message_chunk":
            flush()
            if turn is not None and turn.tools:  # words after tool calls are the model's next turn
                turn = None
            agent(at).text += text_of(update.get("content"))
        elif kind == "agent_thought_chunk":
            flush()
            if turn is not None and turn.tools:
                turn = None
        elif kind == "tool_call":
            flush()
            named = (update.get("_meta") or {}).get("x.ai/tool") or {}
            name = str(named.get("name") or update.get("title") or "tool")
            tool = ToolUse(str(update.get("toolCallId") or ""), name, "other", {}, started_at=at)
            _apply(tool, update, at)
            calls[tool.id] = tool
            agent(at).tools.append(tool)
        elif kind == "tool_call_update":
            if tool := calls.get(str(update.get("toolCallId") or "")):
                _apply(tool, update, at)
        elif kind == "turn_completed":
            flush()
            turn = None
    flush()
    return finish(trace)


SOURCE = Source(NAME, "Grok", roots, discover, read)
