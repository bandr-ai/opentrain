"""Behavior summaries without exposing held-out instructions or transcripts."""
from __future__ import annotations

import re
import statistics


def pytest_credit(output: str) -> float | None:
    # Use only the final pytest summary, not arbitrary matches in tracebacks or test names.
    lines = [line for line in output.splitlines() if re.search(r"\b\d+ (?:passed|failed|error)", line)
             and (" in " in line or line.strip().startswith("="))]
    if not lines:
        return None
    counts = {name: int(n) for n, name in re.findall(r"(\d+) (passed|failed|errors?)\b", lines[-1])}
    total = sum(counts.values())
    return counts.get("passed", 0) / total if total else None


EDIT_TOOLS = {"write", "edit", "write_file", "edit_file"}
SHELL_TOOLS = {"bash", "shell"}
"""What the scaffolds name the tools that change files, and the one that can run anything."""


def edited(messages, patch="", recorded=True):
    """Whether an attempt changed files: its diff decides, however the files were changed. With no diff recorded, an
    edit call says yes and a shell call could have done anything (None: unknown), never "no"."""
    if (patch or "").strip():
        return True
    if recorded:
        return False
    names = {c.get("function", {}).get("name") for m in messages or [] for c in m.get("tool_calls") or []}
    if names & EDIT_TOOLS:
        return True
    return None if names & SHELL_TOOLS or not messages else False


def changed_files(att):
    """``edited`` for a saved attempt. The local box always keeps an attempt's diff; a container attempt says whether
    its diff was recorded (older ones never were)."""
    settings = att.settings or {}
    if settings.get("patch_recorded"):
        return edited(att.messages, att.patch, True)
    got = edited(att.messages, att.patch, False)
    return False if got is None and not (settings.get("trial") or settings.get("where")) else got


def metrics(messages, patch="", recorded=False):
    """``recorded``: whether ``patch`` is the attempt's whole diff, so that an empty one means it changed nothing."""
    assistants = [m for m in messages if m.get("role") == "assistant"]
    tools = [c for m in assistants for c in m.get("tool_calls", [])]
    last = assistants[-1].get("content") if assistants else ""
    done = isinstance(last, str) and last.strip().lower().rstrip(".! ") == "done"
    return {"tool_calls": len(tools), "assistant_turns": len(assistants),
            "edited": edited(messages, patch, recorded), "ended_done": done}


def summary(scores):
    rows = [s for s in scores if s.graded]
    def median(attr):
        vals = [getattr(s, attr) for s in rows if getattr(s, attr) is not None]
        return statistics.median(vals) if vals else None
    known = [s for s in rows if s.edited is not None]
    return {"median_tool_calls": median("tool_calls"), "median_seconds": median("seconds"),
            "edit_share": sum(s.edited for s in known) / len(known) if known else None,
            "done_share": sum(bool(s.ended_done) for s in known) / len(known) if known else None}


def compare(base, candidate, keys=("median_tool_calls", "median_seconds", "edit_share")):
    # Both sides must describe exactly the same tasks that actually ran.
    common = {s.task_id for s in base if s.graded} & {s.task_id for s in candidate if s.graded}
    by_base = {s.task_id: s for s in base}
    by_candidate = {s.task_id: s for s in candidate}
    common = {t for t in common if
              not (by_base[t].task_digest and by_candidate[t].task_digest and
                   by_base[t].task_digest != by_candidate[t].task_digest) and
              not (by_base[t].protocol_digest and by_candidate[t].protocol_digest and
                   by_base[t].protocol_digest != by_candidate[t].protocol_digest)}
    a = summary([s for s in base if s.task_id in common])
    b = summary([s for s in candidate if s.task_id in common])
    collapsed = [k for k in keys
                 if a[k] is not None and b[k] is not None and a[k] > 0 and b[k] < .5 * a[k]]
    return {"shared_tasks": len(common), "base": a, "candidate": b, "collapsed": collapsed,
            "continue": bool(common) and not collapsed}
