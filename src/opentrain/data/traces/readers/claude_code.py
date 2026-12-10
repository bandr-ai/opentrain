"""Claude Code: ``$CLAUDE_CONFIG_DIR/projects/<project>/<session>.jsonl`` (default ``~/.claude``).

One log per session. Subagent transcripts that newer versions write beside it
(``<session>/subagents/agent-*.jsonl``) are merged in as sidechain steps, as are sidechain records
inside the main log (``isSidechain``).

- A user record a person typed becomes a ``user`` step (cleaned with
  :func:`clean_prompt`). Other user-role text (task notifications, PR-watch updates, compaction
  summaries, ``isMeta`` skill bodies, interrupt markers, a subagent's own prompt) becomes ``system``.
- Assistant records that share a ``message.id`` (Claude Code writes one record per content block)
  are merged into one ``agent`` step. Thinking blocks are dropped.
- Each ``tool_use`` is paired with its ``tool_result`` (text, ``is_error``; an exit code when the
  text carries one).
- ``MultiEdit`` becomes one ``edit`` ToolUse per edit (ids ``<id>#<n>``), each carrying the
  call's output, so ``old``/``new`` stay one replacement each.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path

from opentrain.data.traces import Step, ToolKind, ToolUse, Trace
from opentrain.data.traces.readers._util import (
    Source,
    canonical,
    env_dir,
    existing,
    exit_code_in,
    finish,
    home,
    iter_jsonl,
    split_instructions,
)

NAME = "claude-code"

_WRAPPERS = re.compile(
    r"<(system-reminder|command-name|command-message|local-command-stdout|"
    r"local-command-stderr|local-command-caveat|artifact-view-context)\b[^>]*>.*?</\1>",
    re.DOTALL,
)


def _ts(record: dict) -> datetime | None:
    raw = record.get("timestamp")
    if not isinstance(raw, str):
        return None
    try:
        ts = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    return ts if ts.tzinfo else ts.replace(tzinfo=UTC)


def _content(record: dict) -> list[dict]:
    message = record.get("message")
    if not isinstance(message, dict):
        return []
    content = message.get("content")
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []


def _result_text(block: dict) -> str:
    content = block.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(b.get("text", "") for b in content if isinstance(b, dict))
    return ""


NOT_HUMAN = re.compile(
    r"^(<task-notification>|Update on pull requests? #?\d*|This session is being continued from a previous"
    r"|Caveat: The messages below were generated|\[Sent to Claude from an artifact|\[Artifact comment sent to Claude)"
)
"""Messages a harness injects into the user's turn: background-task notices, PR-watch updates,
compaction summaries, artifact relays. They arrive as user turns but nobody typed them."""


_ARGS = re.compile(r"<command-args>(.*?)</command-args>", re.DOTALL)


def clean_prompt(text: str) -> str:
    """The words a person typed, without the harness's wrappers and reminders. A slash command's
    arguments are kept: ``/fix the login loop`` carries its ask in them."""
    text = _ARGS.sub(lambda m: m.group(1), text)
    text = _WRAPPERS.sub("", text)
    return text.strip()


def _human_prompt(record: dict) -> str | None:
    """The prompt text when this record is a person speaking, else None."""
    if record.get("type") != "user" or record.get("isSidechain") or record.get("isMeta"):
        return None
    if record.get("isCompactSummary") or record.get("isVisibleInTranscriptOnly"):
        return None
    if record.get("promptSource") == "system" or record.get("turnOrigin") == "task_notification":
        return None
    blocks = _content(record)
    if not blocks or any(b.get("type") == "tool_result" for b in blocks):
        return None
    text = clean_prompt("\n".join(b.get("text", "") for b in blocks if b.get("type") == "text"))
    if not text or NOT_HUMAN.match(text):
        return None
    return text


_KINDS: dict[str, ToolKind] = {
    "Bash": "shell", "BashOutput": "other", "Read": "read", "Edit": "edit", "MultiEdit": "edit",
    "NotebookEdit": "edit", "Write": "write", "Grep": "search", "Glob": "search", "LS": "search",
    "WebFetch": "web", "WebSearch": "web", "Task": "task", "Agent": "task",
}  # fmt: skip


def roots() -> list[Path]:
    base = env_dir("CLAUDE_CONFIG_DIR", home() / ".claude")
    return existing([base / "projects"])


def discover() -> list[str]:
    out: list[str] = []
    for root in roots():
        for project in sorted(p for p in root.iterdir() if p.is_dir()):
            out.extend(str(p) for p in sorted(project.glob("*.jsonl")))
    return out


def tool_uses(block: dict) -> list[ToolUse]:
    """A ``tool_use`` block as ToolUses (several for MultiEdit), without results."""
    name = block.get("name") or "tool"
    raw = block.get("input") if isinstance(block.get("input"), dict) else {}
    tid = str(block.get("id") or "")
    kind: ToolKind = "other" if name.startswith("mcp__") else _KINDS.get(name, "other")
    if name == "MultiEdit" and isinstance(raw.get("edits"), list) and raw["edits"]:
        out = []
        for i, e in enumerate(raw["edits"]):
            e = e if isinstance(e, dict) else {}
            args = canonical("edit", {"file_path": raw.get("file_path"), **e})
            out.append(ToolUse(f"{tid}#{i}", name, "edit", args))
        return out
    if name == "NotebookEdit":
        args = canonical("edit", {**raw, "old": ""})
        args["new"] = raw.get("new_source") or ""
        return [ToolUse(tid, name, "edit", args)]
    return [ToolUse(tid, name, kind, canonical(kind, raw))]


def _records(path: Path) -> list[tuple[dict, bool]]:
    """(record, from a subagent file) for the main log and any subagent logs, in time order."""
    main = [(r, False) for r in iter_jsonl(path)]
    sub_dir = path.with_suffix("") / "subagents"
    subs = sorted(sub_dir.glob("*.jsonl")) if sub_dir.is_dir() else []
    if not subs:
        return main
    merged = list(main)
    for f in subs:
        merged.extend((r, True) for r in iter_jsonl(f))
    # Stable sort by time; records without a timestamp keep the time of the one before them.
    keyed = []
    last = None
    for i, (r, side) in enumerate(merged):
        t = _ts(r) or last
        last = t
        keyed.append((t.timestamp() if t else 0.0, i, r, side))
    keyed.sort(key=lambda k: (k[0], k[1]))
    return [(r, side) for _, _, r, side in keyed]


def read(loc: str) -> Trace | None:
    path = Path(loc)
    recs = _records(path)
    results: dict[str, tuple[dict, object]] = {}
    spawned: dict[str, str] = {}  # an Agent/Task call's id -> the subagent it started (its log's agentId)
    for r, _ in recs:
        if r.get("type") == "user":
            run = r.get("toolUseResult")
            for b in _content(r):
                if b.get("type") == "tool_result" and isinstance(b.get("tool_use_id"), str):
                    results[b["tool_use_id"]] = (b, _ts(r))
                    if isinstance(run, dict) and isinstance(run.get("agentId"), str):
                        spawned[b["tool_use_id"]] = run["agentId"]

    trace = Trace(trace_id=path.stem, agent=NAME, path=str(path), cwd=None, started_at=None, ended_at=None)
    last_msg_id: str | None = None
    for r, from_sub in recs:
        rtype = r.get("type")
        if rtype == "cost-state" and not from_sub:
            # Claude Code's own totals: dollars, and model and tool time in milliseconds.
            for src, dst, scale in (("totalCostUSD", "cost_usd", 1), ("totalAPIDuration", "api_seconds", 1000),
                                    ("totalToolDuration", "tool_seconds", 1000)):
                if isinstance(r.get(src), (int, float)):
                    trace.extra[dst] = r[src] / scale
            continue
        if rtype in ("custom-title", "ai-title") and isinstance(r.get("title") or r.get("customTitle"), str):
            trace.extra.setdefault("title", r.get("customTitle") or r.get("title"))
            continue
        if rtype not in ("user", "assistant"):
            continue
        if not from_sub:
            trace.cwd = trace.cwd or r.get("cwd")
            trace.git_branch = trace.git_branch or r.get("gitBranch")
            if r.get("sessionId"):
                trace.trace_id = r["sessionId"] if trace.trace_id == path.stem else trace.trace_id
        side = bool(r.get("isSidechain")) or from_sub
        at = _ts(r)

        if rtype == "user":
            blocks = _content(r)
            if any(b.get("type") == "tool_result" for b in blocks):
                continue
            last_msg_id = None
            prompt = None if side else _human_prompt(r)
            if prompt is not None and not prompt.startswith("[Request interrupted"):
                instructions, prompt = split_instructions(prompt)
                if instructions:
                    trace.steps.append(Step("system", instructions, at=at))
                if prompt:
                    trace.steps.append(Step("user", prompt, at=at))
                continue
            text = clean_prompt("\n".join(b.get("text", "") for b in blocks if b.get("type") == "text"))
            if text:
                trace.steps.append(Step("system", text, at=at, sidechain=side))
            continue

        message = r.get("message") if isinstance(r.get("message"), dict) else {}
        model = message.get("model")
        model = model if isinstance(model, str) and model != "<synthetic>" else None
        texts: list[str] = []
        tools: list[ToolUse] = []
        for b in _content(r):
            if b.get("type") == "text" and b.get("text"):
                texts.append(b["text"])
            elif b.get("type") == "tool_use":
                res, res_at = results.get(str(b.get("id")), (None, None))
                for t in tool_uses(b):
                    t.started_at = at
                    if t.kind == "task" and str(b.get("id")) in spawned:
                        t.args["agent_id"] = spawned[str(b.get("id"))]
                    if res is not None:
                        t.output = _result_text(res)
                        t.is_error = bool(res.get("is_error"))
                        t.ended_at = res_at  # type: ignore[assignment]
                        if t.kind == "shell":
                            t.exit_code = exit_code_in(t.output) if t.is_error else 0
                    tools.append(t)
        if not texts and not tools:
            continue
        msg_id = message.get("id")
        prev = trace.steps[-1] if trace.steps else None
        if msg_id and msg_id == last_msg_id and prev is not None and prev.source == "agent" and prev.sidechain == side:
            prev.text = "\n\n".join(x for x in (prev.text, *texts) if x)
            prev.tools.extend(tools)
            continue
        last_msg_id = msg_id
        trace.steps.append(Step("agent", "\n\n".join(texts), tools=tools, at=at, model=model, sidechain=side,
                                agent_id=r.get("agentId") if side and isinstance(r.get("agentId"), str) else None))
    return finish(trace)


SOURCE = Source(NAME, "Claude Code", roots, discover, read)
