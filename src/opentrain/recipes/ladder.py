"""The recipe ladder: try the cheap recipes first and climb only while climbing pays, measured.

Rungs in cost order: ``prompt`` (a hand-written system prompt on the base model), ``gepa`` (GEPA rewrites it
from graded answers), ``sft``, then ``opd``, ``rejection`` and ``rl`` where the dataset's recipe has them (a
same-family teacher, a grader that runs in the training loop). ``run ladder`` (``kernel/tools/ladder.py``)
runs each rung as an ordinary job; this module holds the rules that decide between them.

Every decision is made on a dev slice: training rows kept out of every rung's training (GEPA's and SFT's
alike), scored against the best so far, row by row (the gate's paired test, ``stats.paired_test``: exact for
pass/fail rows). The sealed held-out rows are never read here; only the winner is scored on them, then gated as
usual: picked on dev, confirmed once on held-out, so the gate counts it as one try.

A rung's comparison ends one of three ways: better beyond chance (the new best), no gain worth climbing for
(the interval rules out a gain of ``MIN_GAIN``: a training rung stops the climb), or undecided (the dev slice is
too small to tell; the climb goes on, and the table says so instead of "no gain"). The climb stops when a rung
meets the goal, when the next rung's estimate is more than the cap has left, or when a training rung is decided
no better. The two prompt rungs are the bar, not a reason to stop: a prompt that does not help says nothing
about training.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

ORDER = ("prompt", "gepa", "sft", "opd", "rejection", "rl")
"""Every rung, cheapest first."""
PROMPT = ("prompt", "gepa")
DEV_ROWS = (30, 100)
"""The most and the usual fewest training rows a dev slice takes (a quarter of them in between): under 30
pass/fail rows a gain must fix 5 rows and lose none to count, so smaller slices mostly come back undecided."""
MIN_DEV = 12
"""The fewest a dev slice ever takes, and the fewest it leaves to train on."""
MIN_GAIN = 0.05
"""A gain smaller than this is not worth the next rung: a rung whose interval rules it out is decided."""


class LadderError(ValueError):
    pass


def rungs(plan: list[str], asked: list[str] | None = None) -> list[str]:
    """The rungs to climb for a recipe ``plan`` (``prompt`` in it: the base model can be called), cheapest first;
    ``asked`` picks some of them."""
    have = [r for r in ORDER if r in plan or (r == "gepa" and "prompt" in plan)]
    if not asked:
        return have
    bad = [r for r in asked if r not in have]
    if bad:
        raise LadderError(f"{', '.join(bad)} is not a rung for this dataset; its rungs are {', '.join(have)}")
    return [r for r in have if r in asked]


def dev_slice(ids: list[str], size: int | None = None) -> list[str]:
    """Training rows kept out of every rung's training to decide between rungs: the same rows on every run of the
    ladder on this dataset (picked by a hash of the id, not by position)."""
    lo, hi = DEV_ROWS
    n = int(size) if size else max(MIN_DEV, min(max(lo, min(hi, len(ids) // 4)), len(ids) - MIN_DEV))
    if len(ids) - n < MIN_DEV or n < MIN_DEV:
        raise LadderError(f"only {len(ids)} training rows: a dev slice of {n} leaves too few to train on (aim for "
                          f"{lo + 4 * MIN_DEV} or more)")
    return sorted(ids, key=lambda i: hashlib.sha256(f"ladder:{i}".encode()).hexdigest())[:n]


def goal_from(text: str | None) -> float | None:
    """A score to reach from the plan's ``done`` line ("80% exact match", "mean score 0.85"), if it names one."""
    m = re.search(r"(\d+(?:\.\d+)?)\s*%", text or "")
    if m:
        return float(m.group(1)) / 100
    m = re.search(r"(?<![\d.])(0?\.\d+|1\.0+)(?![\d.])", text or "")
    return float(m.group(1)) if m else None


def judge(rung: str, score: float, vs: dict[str, Any], bar: str, goal: float | None) -> tuple[str, bool, bool]:
    """(the decision in words, whether it is the new best, whether the climb stops) for a rung that scored
    ``score`` on the dev slice, ``vs`` its paired difference from the best so far (``bar``; ``ledger.paired``)."""
    beats = vs.get("better", vs["ci"][0] > 0)
    if goal is not None and score >= goal:
        return f"meets the goal {goal:g}: stop here", True, True
    if beats:
        return f"beats {bar} beyond noise: the new best", True, False
    rows, (low, high) = vs.get("rows", 0), vs["ci"]
    if high < MIN_GAIN:
        if rung in PROMPT:
            return f"within noise of {bar}", False, False
        return (f"no gain over {bar} worth the next rung: at most {high:+.3f} on {rows} dev rows; stop climbing",
                False, True)
    undecided = (f"undecided against {bar}: {rows} dev rows cannot tell this gain from noise (interval {low:+.3f} "
                 f"to {high:+.3f})")
    if rung in PROMPT:
        return f"within noise of {bar} ({undecided})", False, False
    return f"{undecided}; climbing on", False, False


def fits(rung: str, estimate: float | None, left: float) -> str | None:
    """Why the next rung does not start for money, or None when it fits."""
    if estimate is None:
        return f"{rung} could not be priced, so it does not start"
    if estimate > left + 1e-9:
        return f"{rung} is estimated at ${estimate:.2f}, more than the ${left:.2f} left: stop climbing"
    return None


def table(rows: list[dict[str, Any]]) -> str:
    """The rungs so far, one line each: what the agent reads each time a rung ends."""
    out = ["rung | version | dev score | vs best (95% CI) | cost | minutes | decision", "--- | --- | --- | --- | --- | --- | ---"]
    for r in rows:
        vs = r.get("vs") or {}
        diff = (f"{vs['delta']:+.3f} [{vs['ci'][0]:+.3f}, {vs['ci'][1]:+.3f}] vs {r.get('bar')}"
                if vs.get("rows") else "-")
        score = f"{r['score']:.3f} ({r.get('rows', 0)} rows)" if r.get("score") is not None else "-"
        out.append(f"{r['rung']} | {r.get('version') or '-'} | {score} | {diff} | ${r.get('cost_usd') or 0:.2f} | "
                   f"{r.get('minutes') if r.get('minutes') is not None else '-'} | {r.get('decision') or ''}")
    return "\n".join(out)
