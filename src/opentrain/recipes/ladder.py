"""The recipe ladder: try the cheap recipes first and climb only while climbing pays, measured.

Rungs in cost order: ``prompt`` (a hand-written system prompt on the base model), ``gepa`` (GEPA rewrites it
from graded answers), ``sft``, then ``opd``, ``rejection`` and ``rl`` where the dataset's recipe has them (a
same-family teacher, a grader that runs in the training loop). ``run ladder`` (``kernel/tools/ladder.py``)
runs each rung as an ordinary job; this module holds the rules that decide between them.

Every decision is made on a dev slice: training rows kept out of every rung's training (GEPA's and SFT's
alike), scored against the best so far, row by row (a paired 95% bootstrap interval on the difference).
The sealed held-out rows are never read here; only the winner is scored on them, then gated as usual.

The climb stops when a rung meets the goal, when the next rung's estimate is more than the cap has left, or
when a training rung does not beat the best so far beyond noise. The two prompt rungs are the bar, not a
reason to stop: a prompt that does not help says nothing about training.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

ORDER = ("prompt", "gepa", "sft", "opd", "rejection", "rl")
"""Every rung, cheapest first."""
PROMPT = ("prompt", "gepa")
DEV_ROWS = (12, 60)
"""The fewest and most training rows a dev slice takes (a quarter of them in between)."""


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
    n = int(size) if size else max(lo, min(hi, len(ids) // 4))
    if len(ids) - n < 12:
        raise LadderError(f"only {len(ids)} training rows: a dev slice of {n} leaves too few to train on (aim for "
                          "60 or more)")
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
    ``score`` on the dev slice, ``vs`` its paired difference from the best so far (``bar``)."""
    beats = vs["ci"][0] > 0
    if goal is not None and score >= goal:
        return f"meets the goal {goal:g}: stop here", True, True
    if beats:
        return f"beats {bar} beyond noise: the new best", True, False
    if rung in PROMPT:
        return f"within noise of {bar}", False, False
    return f"no gain over {bar} beyond noise: stop climbing", False, True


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
