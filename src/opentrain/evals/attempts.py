"""One policy for reading evaluation rows, shared by Metrics (``web.api``), the doctor and the comparison verdict.

A task scored once keeps its binary verdict. A task scored several times keeps its pass rate over its graded
attempts (2 of 4 is 2/4, 50%), never a threshold that would call 4/4 and 2/4 both "passed", and never its last
row alone. Ungraded attempts (``graded`` false, or no verdict) are counted on their own, never as fails.
Two models are compared task by task on those rates: higher is fixed, lower is regressed.
"""
from __future__ import annotations

from math import comb
from typing import Any


def tally(rows: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    """Per task ``{passes, attempts, rate}`` over graded attempts, plus ``ungraded`` attempts and digests seen;
    and overall counts (attempts and tasks counted separately)."""
    by: dict[str, dict[str, Any]] = {}
    graded_attempts = ungraded_attempts = 0
    for r in rows:
        tid = r.get("task_id")
        if not isinstance(tid, str):
            continue
        t = by.setdefault(tid, {"passes": 0, "attempts": 0, "ungraded": 0, "rate": None})
        for k in ("task_digest", "protocol_digest"):  # the last digest seen, as the gate reads it
            if r.get(k):
                t[k] = r[k]
        if r.get("graded", True) is False or not isinstance(r.get("passed"), bool):
            t["ungraded"] += 1
            ungraded_attempts += 1
        else:
            t["attempts"] += 1
            t["passes"] += int(r["passed"])
            graded_attempts += 1
    for t in by.values():
        t["rate"] = t["passes"] / t["attempts"] if t["attempts"] else None
    graded = [t for t in by.values() if t["attempts"]]
    return by, {"attempts": graded_attempts + ungraded_attempts, "graded_attempts": graded_attempts,
                "ungraded_attempts": ungraded_attempts, "tasks": len(by), "graded_tasks": len(graded),
                "ungraded_tasks": len(by) - len(graded)}


def change(a: float | None, b: float | None) -> str:
    """How a task moved between two models, from their pass rates (a binary verdict is a rate of 0 or 1)."""
    if a is None or b is None:
        return "ungraded"
    if b > a:
        return "fixed"
    if b < a:
        return "regressed"
    return "unchanged_pass" if a == 1 else "unchanged_fail"


def sign_test_p(learned: int, lost: int) -> float:
    """Exact two-sided sign test on the tasks that changed: the chance of a split at least this lopsided."""
    n = learned + lost
    if not n:
        return 1.0
    k = min(learned, lost)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def verdict(learned: int, lost: int, alpha: float = 0.05) -> str:
    """``better``, ``worse``, ``close`` or ``same``: a gap is called only when the exact sign test puts chance below
    ``alpha``. Five of five improving is p = 0.0625: still ``close``, too few tasks to call a gain."""
    if not learned + lost:
        return "same"
    if sign_test_p(learned, lost) >= alpha:
        return "close"
    return "better" if learned > lost else "worse"
