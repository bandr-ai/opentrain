"""Where a trace went wrong, and how each request ended: evidence, not judgements.

``moments`` are what the agent reads to name what to fix (skill ``data/diagnose``); ``outcomes`` say
how each request ended (committed, checks passing after the last edit, the person pushing back or
stopping it), so training can keep the requests that ended well.

These are cheap, local checks over a trace, not judgements. Each one points at a moment the
person or the tools pushed back: the person corrected the agent or stopped it, a check kept failing,
the agent edited the same file over and over, a tool call errored. The train agent reads the
moments in batches, names the recurring themes in the person's terms ("keeps using the old auth
API"), and the person picks which ones to fix. Nothing here decides what a theme is.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any

from opentrain.data.traces import EDIT_KINDS, Step, Trace

CORRECTION = re.compile(
    r"^\s*(no\b(?![ ,]+(problem|worries))|nope\b|wrong\b|stop\b|undo\b|revert\b)"
    r"|\b(that'?s not (it|what|right)|not what i (asked|wanted|meant)|i (told you|asked you)|"
    r"you (didn'?t|did not|forgot|broke|missed|ignored)|why did you|"
    r"still (fails|failing|broken|not working|doesn'?t work)|it'?s (still )?broken|"
    r"doesn'?t work|didn'?t work|try again|wrong (file|place|approach)|roll ?back)\b",
    re.IGNORECASE,
)
"""A next message that reads like disagreement. A keyword match is weak evidence (``quality.score`` weighs it at
-0.1): phrases a follow-up request uses as often ("now use Postgres instead of SQLite", "wait, also...", "don't
use X for the new one", "as I said") are left out."""
INTERRUPTED = re.compile(r"^\[Request interrupted", re.IGNORECASE)


def _said(s: Step) -> str:
    """What the person said at this step: their prompt, or the interrupt marker, which the Claude Code reader
    keeps as a system step ("[Request interrupted by user]") so it never reads as a prompt. "" otherwise."""
    text = s.text.strip()
    if s.source == "user" or (s.source == "system" and not s.sidechain and INTERRUPTED.search(text)):
        return text
    return ""
_TEST = re.compile(r"(?<![\w-])(pytest|py\.test|unittest|tox|(npm|pnpm|yarn|bun)( run)? test|vitest|jest|go test|"
                   r"cargo test|make (test|check)|rspec|phpunit|mvn test|gradlew? test|dotnet test|tsc\b|ruff|eslint|"
                   r"mypy|pyright)")


@dataclass
class Moment:
    trace: str
    agent: str
    request: int
    kind: str
    """``pushback`` (the next prompt reads like the person disagreeing; a keyword match, for the agent to
    review), ``interrupted``, ``failing_check``, ``churn`` or ``tool_errors``."""
    detail: str
    prompt: str
    """The request the moment belongs to (clipped)."""
    cwd: str | None
    at: str | None

    def public(self) -> dict[str, Any]:
        return asdict(self)


def _clip(text: str, n: int = 400) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


def moments(trace: Trace) -> list[Moment]:
    out: list[Moment] = []
    req = -1
    prompt = ""
    checks: Counter = Counter()
    edits: Counter = Counter()
    errors = 0

    def flush() -> None:
        nonlocal errors
        base = dict(trace=trace.trace_id, agent=trace.agent, request=req, prompt=_clip(prompt), cwd=trace.cwd,
                    at=trace.started_at.isoformat() if trace.started_at else None)
        for cmd, n in checks.items():
            if n >= 3:
                out.append(Moment(kind="failing_check", detail=f"`{_clip(cmd, 120)}` failed {n} times", **base))
        for path, n in edits.items():
            if n >= 5:
                out.append(Moment(kind="churn", detail=f"edited {path} {n} times", **base))
        if errors >= 4:
            out.append(Moment(kind="tool_errors", detail=f"{errors} tool calls errored", **base))
        checks.clear()
        edits.clear()
        errors = 0

    for s in trace.steps:
        if text := _said(s):
            if req >= 0:
                flush()
                base = dict(trace=trace.trace_id, agent=trace.agent, request=req, prompt=_clip(prompt),
                            cwd=trace.cwd, at=trace.started_at.isoformat() if trace.started_at else None)
                if INTERRUPTED.search(text):
                    out.append(Moment(kind="interrupted", detail="the person stopped the agent", **base))
                elif CORRECTION.search(text[:300]):
                    out.append(Moment(kind="pushback", detail=_clip(text, 300), **base))
            if not INTERRUPTED.search(text):
                req += 1
                prompt = text
            continue
        if s.source != "agent" or s.sidechain:
            continue
        for t in s.tools:
            if t.is_error:
                errors += 1
            if t.kind in EDIT_KINDS and isinstance(t.args.get("path"), str):
                edits[t.args["path"]] += 1
            cmd = t.args.get("command")
            cmd = " ".join(map(str, cmd)) if isinstance(cmd, list) else cmd
            failed = t.is_error or (t.exit_code not in (None, 0))
            if t.kind == "shell" and isinstance(cmd, str) and _TEST.search(cmd) and failed:
                checks[cmd.strip()[:200]] += 1
    if req >= 0:
        flush()
    return out


def summary(traces: list[Trace]) -> dict[str, Any]:
    """Counts of each kind of moment, and how many traces have any."""
    kinds: Counter = Counter()
    with_any = 0
    for t in traces:
        ms = moments(t)
        with_any += bool(ms)
        kinds.update(m.kind for m in ms)
    return {"traces": len(traces), "traces_with_moments": with_any, "moments": dict(kinds.most_common())}


def outcomes(trace: Trace) -> list[dict[str, Any]]:
    """How each request ended, in the order of ``traces.sft.requests``: facts from the trace only."""
    from opentrain.data.traces import changes_files

    reqs: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    last_edit_seen = False
    subs: dict[str, list[Step]] = {}  # a subagent's work counts for the request that started it, as it is trained
    for s in trace.steps:
        if s.source == "agent" and s.sidechain and s.agent_id:
            subs.setdefault(s.agent_id, []).append(s)
    for s in trace.steps:
        if text := _said(s):
            if cur is not None:
                cur["interrupted"] = cur["interrupted"] or bool(INTERRUPTED.search(text))
                cur["pushback"] = bool(CORRECTION.search(text[:300])) and not INTERRUPTED.search(text)
            if INTERRUPTED.search(text):
                continue
            cur = {"changed_code": False, "committed": False, "checks": None, "pushback": False,
                   "interrupted": False}
            reqs.append(cur)
            last_edit_seen = False
            continue
        if cur is None or s.source != "agent" or s.sidechain:
            continue
        calls = [t for t in s.tools if t.kind == "task" and t.args.get("agent_id") in subs]
        tools = [t for t in s.tools if t not in calls]  # the order traces_sft.inline_subagents trains them in
        tools += [x for t in calls for st in subs[str(t.args["agent_id"])] for x in st.tools]
        for t in tools:
            cmd = t.args.get("command")
            cmd = " ".join(map(str, cmd)) if isinstance(cmd, list) else (cmd or "")
            if changes_files(t):
                cur["changed_code"] = last_edit_seen = True
                cur["checks"] = None  # only checks after the last edit say how the work ended
            if t.kind == "shell" and isinstance(cmd, str):
                if "git commit" in cmd and not (t.is_error or t.exit_code not in (None, 0)):
                    cur["committed"] = True
                if _TEST.search(cmd) and last_edit_seen:
                    failed = t.is_error or t.exit_code not in (None, 0)
                    cur["checks"] = "failed" if failed else "passed"
    for r in reqs:
        r["ended_well"] = bool(r["changed_code"] and not r["pushback"] and not r["interrupted"]
                               and r["checks"] != "failed")
    return reqs
