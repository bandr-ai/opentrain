"""Behavior summaries without exposing held-out instructions or transcripts."""
from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

EDIT_TOOLS = frozenset({"write", "edit", "write_file", "edit_file"})

_SUMMARY_LINE = re.compile(r"\b\d+ (?:passed|failed|errors?)\b")
_COUNT = re.compile(r"(\d+) (passed|failed|errors?)\b")
_LISTED = re.compile(r"^(?:FAILED|ERROR) (\S+)(?: - .*)?$", re.M)


def pytest_outcome(output: str) -> dict | None:
    """The final pytest summary of a test run: counts (passed, failed, errors) and the tests it lists as failed
    or errored (node ids, or a file path for an error collecting that file). Only the summary is read, never
    arbitrary matches in tracebacks or test names. None when the output has no pytest summary."""
    lines = [line for line in (output or "").splitlines() if _SUMMARY_LINE.search(line)
             and (" in " in line or line.strip().startswith("="))]
    if not lines:
        return None
    counts = {"passed": 0, "failed": 0, "errors": 0}
    for n, name in _COUNT.findall(lines[-1]):
        counts["errors" if name.startswith("error") else name] += int(n)
    listed = list(dict.fromkeys(m.group(1).strip() for m in _LISTED.finditer(output or "")))
    return {**counts, "listed": listed}


def fail_before(output: str) -> dict | None:
    """What fails before the agent starts, from the do-nothing control's test run: the tests (or test files that
    cannot even be collected) the task's fix has to turn to passing, and how many tests ran then. None when the
    run does not name every failure (not pytest, or a summary that lists fewer failures than it counts): then
    partial credit cannot be computed for the task, rather than falling back to the all-tests ratio."""
    o = pytest_outcome(output)
    if o is None or not o["listed"] or o["failed"] + o["errors"] != len(o["listed"]):
        return None
    return {"tests": o["listed"], "ran": o["passed"] + o["failed"] + o["errors"]}


def _unit_failed(unit: str, listed: set[str]) -> bool:
    if unit in listed:
        return True
    file = unit.split("::", 1)[0]
    if file in listed:  # the whole file could not be collected
        return True
    return "::" not in unit and any(x.startswith(unit + "::") for x in listed)


def fail_before_credit(output: str, record: dict | None, passed: bool | None = None) -> float | None:
    """Partial credit: the share of the tests that failed before the agent started that pass after it.

    Tests that already passed before count for nothing (a suite of 30 with one target test would otherwise
    score 0.97 for doing nothing). ``record``: ``fail_before`` of the task's do-nothing control; without one the
    credit is None (unknown), never the all-tests ratio. Fewer tests running than before (deleted, or the suite
    no longer collects) is 0: the target tests did not pass."""
    if not record or not record.get("tests"):
        return None
    if passed is True:
        return 1.0
    o = pytest_outcome(output)
    if o is None:
        return None
    if o["failed"] + o["errors"] != len(o["listed"]):
        return None  # cannot tell which tests failed
    if o["passed"] + o["failed"] + o["errors"] < int(record.get("ran") or 0):
        return 0.0
    listed = set(o["listed"])
    units = list(record["tests"])
    return round(sum(not _unit_failed(u, listed) for u in units) / len(units), 4)


def f2p_credit(tests: dict | None, fail_to_pass, pass_to_pass=(), passed: bool | None = None) -> float | None:
    """Partial credit from the task's own per-test controls (``Controls.fail_to_pass`` / ``pass_to_pass``, what
    grading uses): the share of fail-to-pass tests that pass, and 0 when a pass-to-pass test broke (grading would
    fail it for that alone). ``tests``: the attempt's per-test outcomes (``workspace.pytest_outcomes``). None when
    the task records no fail-to-pass tests or the run printed no per-test outcomes."""
    f2p = list(fail_to_pass or ())
    if not f2p:
        return None
    if passed is True:
        return 1.0
    if not tests:
        return None
    if any(tests.get(t) != "passed" for t in pass_to_pass or ()):
        return 0.0
    return round(sum(tests.get(t) == "passed" for t in f2p) / len(f2p), 4)


def task_credit(task, output: str, record: dict | None, passed: bool | None = None,
                tests: dict | None = None) -> float | None:
    """One attempt's partial credit. A task whose controls recorded fail-to-pass tests is credited on those
    (``f2p_credit``: the same tests grading uses); otherwise, on the tests the do-nothing control saw fail
    (``fail_before_credit`` over ``record``), the fallback for tasks certified before per-test controls."""
    f2p = tuple(getattr(task, "fail_to_pass", ()) or ())
    if f2p:
        if tests is None:
            from opentrain.data.workspace import pytest_outcomes

            tests = pytest_outcomes(output or "")
        return f2p_credit(tests, f2p, tuple(getattr(task, "pass_to_pass", ()) or ()), passed)
    return fail_before_credit(output, record, passed) if record else None


def _calls(messages) -> list[dict]:
    return [c for m in messages if m.get("role") == "assistant" for c in m.get("tool_calls") or []]


def _name(call: dict) -> str | None:
    return (call.get("function") or {}).get("name") or call.get("name")


def metrics(messages, patch=""):
    assistants = [m for m in messages if m.get("role") == "assistant"]
    tools = [c for m in assistants for c in m.get("tool_calls", [])]
    last = assistants[-1].get("content") if assistants else ""
    done = isinstance(last, str) and last.strip().lower().rstrip(".! ") == "done"
    edited = bool(patch.strip()) or any(c.get("function", {}).get("name") in EDIT_TOOLS for c in tools)
    return {"tool_calls": len(tools), "assistant_turns": len(assistants), "edited": edited, "ended_done": done}


def data_stats(path: Path | str | None) -> dict | None:
    """How the training data behaves, in the same terms as an eval attempt: the median tool calls per trained
    episode, and the share of episodes that edit a file with an edit or write call (``edit_share``, comparable
    with an attempt's). ``edit_call_share``: the share of all trained calls that are edits. None without
    agent episodes (rows with ``messages`` and tool calls)."""
    if not path:
        return None
    try:
        text = Path(path).read_text()
    except OSError:
        return None
    calls_per, edits_per, total, edit_calls = [], [], 0, 0
    for line in text.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        msgs = row.get("messages") if isinstance(row, dict) else None
        if not isinstance(msgs, list):
            continue
        calls = _calls([m for m in msgs if isinstance(m, dict)])
        if not calls:
            continue
        edits = sum(_name(c) in EDIT_TOOLS for c in calls)
        calls_per.append(len(calls))
        edits_per.append(edits > 0)
        total, edit_calls = total + len(calls), edit_calls + edits
    if not calls_per:
        return None
    return {"episodes": len(calls_per), "median_tool_calls": statistics.median(calls_per),
            "edit_share": round(sum(edits_per) / len(edits_per), 4),
            "edit_call_share": round(edit_calls / total, 4) if total else None}


def summary(scores):
    rows = [s for s in scores if s.graded]
    def median(attr):
        vals = [getattr(s, attr) for s in rows if getattr(s, attr) is not None]
        return statistics.median(vals) if vals else None
    known = [s for s in rows if s.edited is not None]
    return {"median_tool_calls": median("tool_calls"), "median_seconds": median("seconds"),
            "edit_share": sum(s.edited for s in known) / len(known) if known else None,
            "done_share": sum(bool(s.ended_done) for s in known) / len(known) if known else None}


CHECKED = ("median_tool_calls", "median_seconds", "edit_share")


def compare(base, candidate, data: dict | None = None, keys=CHECKED):
    """The candidate's behavior against the base model's on the same tasks, and against the training data's
    when ``data`` (``data_stats``) is given. A measure (of ``keys``) collapses when the candidate is under half
    the base's and, where the data measures it too, under half the data's: a version that behaves like what it
    was trained on is doing what training asked, even when that is far from the base."""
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

    def low(ref, k):
        return ref.get(k) is not None and b[k] is not None and ref[k] > 0 and b[k] < .5 * ref[k]

    collapsed = [k for k in keys if low(a, k) and (not data or data.get(k) is None or low(data, k))]
    out = {"shared_tasks": len(common), "base": a, "candidate": b, "collapsed": collapsed,
           "continue": bool(common) and not collapsed}
    if data:
        out["data"] = {k: data.get(k) for k in ("episodes", "median_tool_calls", "edit_share", "edit_call_share")}
        out["trained_vs_did"] = trained_vs_did(data, b)
    return out


def trained_vs_did(data: dict, did: dict) -> str:
    """One line: how the training data behaved and how the candidate behaved."""
    def pct(x):
        return "?" if x is None else f"{x:.0%}"

    def num(x):
        return "?" if x is None else f"{x:g}"

    return (f"trained on episodes with a median of {num(data.get('median_tool_calls'))} tool calls, "
            f"{pct(data.get('edit_share'))} editing a file; did a median of {num(did.get('median_tool_calls'))} "
            f"tool calls, {pct(did.get('edit_share'))} editing a file")
