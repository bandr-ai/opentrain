"""Which way a recorded score is better, read from structured fields only.

One place for every comparison of recorded scores (targets, the person's checks, the best result so far). A
direction comes from the record itself: a scorer's ``higher_is_better``, an eval's or grader's ``direction`` or
``lower_is_better``; a per-row test's mean score (a pass rate or a mean grade) is higher-is-better. Failing that,
the plan's structured target (``brief.target.direction``) says it. Nothing is guessed from words or from the size
of a number: when no field says, the direction is unknown (None) and nothing is compared.
"""

from __future__ import annotations

from typing import Any


def higher_better(ev: dict[str, Any] | None, target: Any = None) -> bool | None:
    """True when higher is better for this eval record, False when lower is, None when nothing says."""
    ev = ev or {}
    grader = ev.get("grader") if isinstance(ev.get("grader"), dict) else {}
    for d in (ev.get("summary") or {}, ev, grader):
        hib = d.get("higher_is_better")
        if isinstance(hib, bool):
            return hib
        if d.get("lower_is_better") is True:
            return False
        way = str(d.get("direction") or "").strip().lower()
        if way in ("higher", "lower"):
            return way == "higher"
    summary = ev.get("summary") or {}
    if summary.get("graded") and not summary.get("metric"):
        return True  # a per-row test: the mean of row grades, a pass rate
    if isinstance(target, dict) and str(target.get("direction") or "").lower() in ("higher", "lower"):
        return target["direction"].lower() == "higher"
    return None


def value(ev: dict[str, Any] | None) -> float | None:
    v = ((ev or {}).get("summary") or {}).get("mean_score")
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def meets(have: float, want: float, higher: bool) -> bool:
    return have >= want if higher else have <= want
