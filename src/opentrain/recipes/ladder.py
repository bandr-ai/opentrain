"""The recipe ladder: a climb the agent plans (which rungs, in what order, why, when to stop), measured.

Rungs: ``prompt`` (a hand-written system prompt on the base model), ``gepa`` (GEPA rewrites it from graded
answers), ``sft``, ``opd``, ``rejection`` and ``rl`` where the dataset's recipe has them (a same-family teacher,
a grader that runs in the training loop), and ``custom`` when the chat's filed design is a method OpenTrain has
no built-in for (its own script, run as a command, its weights scored like any rung's). Which of them suit this
person's data, model and goal is the agent's call, made with its reasons; the prompt rungs, when asked for, run
first and together as the bar, and the training rungs run in the order given. ``run ladder``
(``kernel/tools/ladder.py``) runs each as an ordinary job; this module holds the rules that measure them.

Every decision is made on a dev slice: training rows kept out of every rung's training (GEPA's and SFT's
alike), scored against the best so far, row by row (the gate's paired test, ``stats.paired_test``: exact for
pass/fail rows). The sealed held-out rows are never read here; only the winner is scored on them, then gated as
usual: picked on dev, confirmed once on held-out, so the gate counts it as one try.

A rung's comparison ends one of three ways: better beyond chance (the new best), no gain (the interval rules out
the gain the gate would promote, its size floor for that baseline, ``rule.Rule.floor``), or undecided (the dev
slice is too small to tell; the table says so instead of "no gain"). Each result is reported and the climb goes on
to the next planned rung; it stops early only when a rung meets the goal, or when the agent asked for that
(``on_no_gain: "stop"``: a training rung decided no better ends it, though the filed design's own rung still runs).
"""

from __future__ import annotations

import hashlib
from typing import Any

ORDER = ("prompt", "gepa", "sft", "opd", "rejection", "rl", "custom")
"""Every rung, simplest first: how the rungs are listed, not the order they run in."""
CUSTOM = "custom"
"""The filed design's own method (``recipes.design.CUSTOM``): a rung only when the design is custom."""
PROMPT = ("prompt", "gepa")
DEV_ROWS = (30, 100)
"""With no size given (a stated default, shown as defaulted with the result): the most and the usual fewest
training rows a dev slice takes, a quarter of them in between: under 30 pass/fail rows a gain must fix 5 rows and
lose none to count, so smaller slices mostly come back undecided."""
MIN_DEV = 12
"""The fewest a defaulted dev slice takes, and the fewest it leaves to train on."""


class LadderError(ValueError):
    pass


def available(plan: list[str], custom: bool = False) -> list[str]:
    """The rungs a recipe ``plan`` has (``prompt`` in it: the base model can be called), and ``custom`` when the
    chat's filed design is custom (``custom``)."""
    return [r for r in ORDER if r in plan or (r == "gepa" and "prompt" in plan) or (r == CUSTOM and custom)]


def rungs(plan: list[str], asked: list[str] | None, custom: bool = False) -> list[str]:
    """The rungs the agent asked for, in its order; each must be one the recipe has, and none twice."""
    have = available(plan, custom)
    if not asked:
        raise LadderError(f"name the rungs to climb, in order, and why: this dataset has {', '.join(have)}. Which "
                          "suit it depends on its rows, the base model and the goal")
    bad = [r for r in asked if r not in have]
    if bad:
        raise LadderError(f"{', '.join(bad)} is not a rung for this dataset; its rungs are {', '.join(have)}")
    if len(set(asked)) != len(asked):
        raise LadderError("a rung appears twice: each runs once per climb")
    return list(asked)


def dev_slice(ids: list[str], size: int | None = None, prompts: dict[str, str] | None = None) -> list[str]:
    """Training rows kept out of every rung's training to decide between rungs: the same rows on every run of the
    ladder on this dataset (picked by a hash, not by position). ``size``: how many, as given; else a
    quarter of the rows within ``DEV_ROWS``, leaving at least ``MIN_DEV`` to train on. ``prompts``: each id's
    prompt key; rows sharing a prompt (several answers to one question) go to the same side, so no rung is
    decided on a question it trained on."""
    if size:
        n = int(size)
        if n < 1 or len(ids) - n < 1:
            raise LadderError(f"{len(ids)} training rows: a dev slice of {n} leaves "
                              + ("no row to decide on" if n < 1 else "no row to train on") + "; set dev_rows")
    else:
        lo, hi = DEV_ROWS
        n = max(MIN_DEV, min(max(lo, min(hi, len(ids) // 4)), len(ids) - MIN_DEV))
        if len(ids) - n < MIN_DEV or n < MIN_DEV:
            raise LadderError(f"only {len(ids)} training rows: a default dev slice of {n} leaves too few to train "
                              f"on (aim for {lo + 4 * MIN_DEV} or more, or set dev_rows)")
    group = (lambda i: prompts.get(i, i)) if prompts else (lambda i: i)
    groups: dict[str, list[str]] = {}
    for i in ids:
        groups.setdefault(group(i), []).append(i)
    order = sorted(groups, key=lambda k: (hashlib.sha256(f"ladder:{k}".encode()).hexdigest(), k))
    least = 1 if size else MIN_DEV
    keys, taken = set(), 0
    for k in order:  # whole questions, as close to n as they allow without going over
        if taken + len(groups[k]) <= n:
            keys.add(k)
            taken += len(groups[k])
    for k in order:  # too few: the next whole questions, past n
        if taken >= least:
            break
        if k not in keys:
            keys.add(k)
            taken += len(groups[k])
    left = len(ids) - taken
    if left < least or len(keys) == len(groups):
        raise LadderError(f"{len(ids)} training rows on {len(groups)} distinct prompts: no dev slice of whole "
                          f"prompts near {n} rows leaves " + (f"{least} or more" if least > 1 else "a row")
                          + " to train on (every answer to one prompt stays on one side); add rows or set dev_rows")
    return [i for k in order if k in keys for i in groups[k]]

def goal_from(brief: dict[str, Any] | None) -> float | None:
    """The score to reach from the plan brief's structured ``target`` ({score, metric}), if it set one. Never read
    from the words of its ``done`` line: "cut handling time 30%" or "beat base by 5%" is no absolute score, and
    taking it for one stopped the climb at the first rung."""
    target = (brief or {}).get("target")
    if isinstance(target, dict) and target.get("direction") == "lower":
        return None  # a latency, size or cost aim: not a dev score the climb can stop at
    score = target.get("score") if isinstance(target, dict) else None
    return float(score) if isinstance(score, (int, float)) and not isinstance(score, bool) else None


def judge(rung: str, score: float, vs: dict[str, Any], bar: str, goal: float | None,
          on_no_gain: str = "continue") -> tuple[str, bool, bool]:
    """(the decision in words, whether it is the new best, whether the climb stops) for a rung that scored
    ``score`` on the dev slice, ``vs`` its paired difference from the best so far (``bar``; ``ledger.paired``).
    ``on_no_gain``: what a training rung decided no better does to the climb (continue, the default, or stop
    when the agent asked)."""
    if goal is not None and score >= goal:
        return f"meets the goal {goal:g}: stop here", True, True
    if vs["better"]:
        return f"beats {bar} beyond noise: the new best", True, False
    rows, (low, high) = vs.get("rows", 0), vs["ci"]
    if vs["decided"]:  # not better, and the interval rules out a gain worth having
        if rung in PROMPT:
            return f"within noise of {bar}", False, False
        if on_no_gain == "continue":
            return f"no gain over {bar}: at most {high:+.3f} on {rows} dev rows; climbing on as planned", False, False
        return (f"no gain over {bar}: at most {high:+.3f} on {rows} dev rows; stopping, as on_no_gain asked",
                False, True)
    undecided = (f"undecided against {bar}: {rows} dev rows cannot tell this gain from noise (interval {low:+.3f} "
                 f"to {high:+.3f})")
    if rung in PROMPT:
        return f"within noise of {bar} ({undecided})", False, False
    return f"{undecided}; climbing on", False, False


def table(rows: list[dict[str, Any]]) -> str:
    """The rungs so far, one line each: what the agent reads each time a rung ends."""
    out = ["rung | version | dev score | vs best (95% CI) | cost | minutes | decision", "--- | --- | --- | --- | --- | --- | ---"]
    for r in rows:
        vs = r.get("vs") or {}
        diff = (f"{vs['delta']:+.3f} [{vs['ci'][0]:+.3f}, {vs['ci'][1]:+.3f}] vs {r.get('bar')}"
                if vs.get("rows") else "-")
        score = f"{r['score']:.3f} ({r.get('rows', 0)} rows)" if r.get("score") is not None else "-"
        out.append(f"{r['rung']} | {r.get('version') or '-'} | {score} | {diff} | ${r.get('cost_usd') or 0:.2f} | "
                   f"{r.get('minutes') if r.get('minutes') is not None else '-'} | {r.get('decision') or ''}"
                   + (f" ({r['note']})" if r.get("note") else ""))
    return "\n".join(out)
