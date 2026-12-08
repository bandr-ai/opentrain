"""Sessions for the bench and the miner, from every coding agent's logs.

The readers in :mod:`opentrain.data.traces.readers` turn each agent's logs (Claude Code, Codex, Cursor,
opencode, Gemini CLI, Cline, Aider, pi, Copilot, Grok) into one :class:`~opentrain.data.traces.Trace` shape.
:func:`from_trace` derives what the yield judge and the miner need from a trace: the folder and
branch, start and end, the person's prompts in order, the files edited, every test command run and
what it reported, and a time split.

Where a log lacks something the session is still built, with the gap left for the judge to name:
no folder recorded gives "no repo state", no test run gives "checks not run or failed". A log with
no timestamp at all cannot place its work in the repo's history, so it is reported unreadable.

Time is split by walking the main chain's events in order and attributing each gap to what the
session was waiting on when the gap began:

- the next event is a person's prompt                   -> human
- a tool call is still waiting for its result           -> tool
- otherwise (a prompt or a result was just handed over) -> model

Parallel tool calls are counted once, as wall-clock time. A subagent's events are left out of the
timeline: from the main loop's view a subagent is one long tool call, and that is where its time
lands. A model or tool gap longer than ``IDLE_CAP`` is a laptop lid closing, not work, and is counted
as idle. Agents that record no result times leave their tool calls untimed (``Session.untimed``).
"""

from __future__ import annotations

import os
import re
from datetime import UTC, datetime

from opentrain.data.sessions.model import Interval, Session, TestRun, ToolCall
from opentrain.data.traces import Trace, changes_files
from opentrain.data.traces.own_logs import own_prompt, own_tool

IDLE_CAP = 30 * 60.0

TEST_COMMAND = re.compile(
    r"(?<![\w-])("
    r"pytest|py\.test|python3? -m (pytest|unittest)|tox|nox"
    r"|(npm|pnpm|yarn|bun)( run)? test\b|vitest|jest|mocha|playwright test"
    r"|go test|cargo (test|nextest)|make (test|check)\b|ctest"
    r"|rspec|bundle exec rake( test)?|phpunit|mvn( -\S+)* test|gradlew? test|dotnet test|mix test|swift test"
    r")"
)
_FAIL = re.compile(
    r"(\b\d+ (failed|failing|errors?)\b|^FAILED\b|^FAIL\b|Tests?:\s+\d+ failed|test result: FAILED"
    r"|^--- FAIL|AssertionError|Traceback \(most recent call last\)|ERRORS? collecting)",
    re.MULTILINE,
)
_ZERO_FAIL = re.compile(r"\b0 (failed|failing|errors?)\b")

PERSISTENT_SHELL = {"claude-code", "cursor", "cline", "copilot"}
"""Agents whose shell keeps its folder between commands (a bare ``cd web`` moves the next command).
The others (Codex, opencode, Gemini CLI, pi, Grok) start each command afresh in the session's folder or
the folder the call names."""

_WORKDIR_KEYS = ("workdir", "cwd", "directory", "dir_path", "working_directory")


def shell_cd(command: str, here: str) -> str:
    """Where the shell is after ``command``, following top-level ``cd`` (not those in a subshell)."""
    depth = 0
    for seg in re.split(r"&&|\|\||;|\n", command):
        s = seg.strip()
        opened = s.count("(") - s.count(")")
        if depth == 0 and (s.startswith("cd ") or s == "cd"):
            target = s[3:].strip().strip("'\"") if s != "cd" else "~"
            if target and not target.startswith("-") and "$(" not in target:
                here = os.path.normpath(os.path.join(here, os.path.expanduser(target)))
        depth = max(0, depth + opened)
    return here


def classify_test_result(text: str, is_error: bool) -> str:
    if _FAIL.search(text) and not (_ZERO_FAIL.search(text) and not re.search(r"\b[1-9]\d* failed", text)):
        return "fail"
    return "fail" if is_error else "pass"


def _abs(path: str, cwd: str | None) -> str:
    p = os.path.expanduser(path)
    if os.path.isabs(p) or not cwd:
        return p
    return os.path.normpath(os.path.join(cwd, p))


def _workdir(args: dict, here: str | None, cwd: str | None) -> str | None:
    """The folder a shell call names for itself (Codex ``workdir``, Gemini ``directory``), else ``here``."""
    for k in _WORKDIR_KEYS:
        v = args.get(k)
        if isinstance(v, str) and v.strip():
            return _abs(v.strip(), cwd)
    return here


def is_own(trace: Trace) -> bool:
    """A log OpenTrain caused (its graders' and commit rewrites' ``claude -p`` calls, its agent chats):
    not the person's work, though it lands in their agent's history."""
    prompts = trace.prompts
    return own_prompt(prompts[0] if prompts else None) or any(
        own_tool(t.name) for t in trace.tool_uses(main_only=False)
    )


def prompts_before_work(trace: Trace) -> int:
    """How many of the person's prompts came before the agent's first file change. Later prompts react to
    the work in progress ("no, the bug is in X"), so they can carry the answer: a task's instruction is built
    from these first ones only."""
    seen = 0
    for step in trace.steps:
        if step.sidechain:
            continue
        if step.source == "user" and step.text.strip():
            seen += 1
        elif step.source == "agent" and any(changes_files(t) for t in step.tools):
            return max(1, seen)
    return max(1, seen)


def from_trace(trace: Trace, idle_cap: float = IDLE_CAP) -> Session | None:
    """The session a trace records. None when the log has no timestamp to place it in time."""
    if trace.started_at is None:
        return None
    prompts = trace.prompts
    tool_calls: list[ToolCall] = []
    tests: list[TestRun] = []
    edited = [_abs(p, trace.cwd) for p in trace.edited_files]
    edited = list(dict.fromkeys(edited))
    shell_edits = False
    persistent = trace.agent in PERSISTENT_SHELL
    shell_here = trace.cwd

    # Main-chain timeline: (time, order, kind, payload)
    timeline: list[tuple[datetime, int, str, object]] = []
    last_at = trace.started_at
    n = 0
    for step in trace.steps:
        at = step.at or last_at
        last_at = at
        side = step.sidechain
        if step.source == "user":
            if step.at and not side:
                timeline.append((step.at, n, "prompt", None))
                n += 1
            continue
        if step.source == "system":
            if step.at and not side and step.text.strip():
                timeline.append((step.at, n, "injected", None))
                n += 1
            continue
        keys: list[int] = []
        results: list[tuple[datetime, int, str, object]] = []
        for t in step.tools:
            key = len(tool_calls)
            started = t.started_at or at
            command = t.args.get("command") if t.kind == "shell" else None
            if isinstance(command, list):
                command = " ".join(map(str, command))
            failed = t.is_error or t.exit_code not in (None, 0)
            tool_calls.append(ToolCall(t.id or str(key), t.name, started, t.ended_at, failed,
                                       command if isinstance(command, str) else None, side))
            keys.append(key)
            if t.ended_at and not side:
                results.append((t.ended_at, 0, "result", [key]))
            if t.kind not in ("edit", "write", "patch") and changes_files(t):
                shell_edits = True
            if not isinstance(command, str):
                continue
            where = _workdir(t.args, shell_here, trace.cwd)
            if TEST_COMMAND.search(command):
                if t.output is None and t.exit_code is None and not t.is_error:
                    outcome = "unknown"
                else:
                    outcome = classify_test_result(t.output or "", failed)
                tests.append(TestRun(t.id or str(key), command[:500], started, outcome, where))  # type: ignore[arg-type]
            if persistent and shell_here and not side:
                shell_here = shell_cd(command, shell_here)
        if step.at and not side:
            timeline.append((step.at, n, "assistant", keys))
            n += 1
        for r_at, _, kind, payload in results:
            timeline.append((r_at, n, kind, payload))
            n += 1

    timeline.sort(key=lambda e: (e[0], e[1]))
    intervals: list[Interval] = []
    pending: set[int] = set()
    for i, (ts, _, kind, payload) in enumerate(timeline):
        if kind == "assistant":
            pending.update(payload)  # type: ignore[arg-type]
        elif kind == "result":
            pending.difference_update(payload)  # type: ignore[arg-type]
        elif kind == "prompt":
            pending.clear()
        if i + 1 == len(timeline):
            break
        nxt_ts, _, nxt_kind, _ = timeline[i + 1]
        if nxt_ts <= ts:
            continue
        if nxt_kind == "prompt":
            gap = "human"
        elif pending or nxt_kind == "injected":
            gap = "tool"
        else:
            gap = "model"
        if gap != "human" and (nxt_ts - ts).total_seconds() > idle_cap:
            gap = "idle"
        intervals.append(Interval(gap, ts, nxt_ts))  # type: ignore[arg-type]

    started = timeline[0][0] if timeline else trace.started_at
    ended = timeline[-1][0] if timeline else (trace.ended_at or trace.started_at)
    extra = {k: trace.extra[k] for k in ("title",) if k in trace.extra}
    extra["prompts_before_work"] = prompts_before_work(trace)
    if shell_edits:
        extra["shell_edits"] = True
    return Session(
        session_id=trace.trace_id,
        agent=trace.agent,
        path=trace.path,
        cwd=trace.cwd,
        git_branch=trace.git_branch,
        started_at=started,
        ended_at=max(ended, started),
        instruction=prompts[0] if prompts else None,
        human_turns=len(prompts),
        prompts=prompts,
        tool_calls=tool_calls,
        intervals=intervals,
        test_runs=tests,
        files_edited=edited,
        models=list(trace.models),
        cost_usd=trace.extra.get("cost_usd"),
        reported_api_seconds=trace.extra.get("api_seconds"),
        reported_tool_seconds=trace.extra.get("tool_seconds"),
        untimed=sum(1 for c in tool_calls if c.ended_at is None and not c.sidechain),
        extra=extra,
    )


def load_all(
    sources: list[str] | None = None, since: datetime | None = None
) -> tuple[list[Session], list[tuple[str, str]]]:
    """Every readable session from every agent's logs (or the named ``sources``), plus
    ``(location, reason)`` for each log that was not used. OpenTrain's own runs are left out."""
    from opentrain.data.traces.readers import read_all

    if since is not None and since.tzinfo is None:
        since = since.replace(tzinfo=UTC)
    traces, unreadable = read_all(sources, since=since)
    sessions: list[Session] = []
    for t in traces:
        if is_own(t):
            unreadable.append((t.path, "OpenTrain's own run"))
            continue
        s = from_trace(t)
        if s is None:
            unreadable.append((t.path, "no timestamps in log"))
        elif since is not None and s.started_at < since:
            continue
        else:
            sessions.append(s)
    return sessions, unreadable
