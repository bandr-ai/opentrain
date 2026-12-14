"""How hard a task is, from the shape of its answer alone (no model run).

A task's difficulty is mostly set by the change it asks for, not by how the request is worded: across
45,769 SWE tasks, static features of the reference patch predict whether an agent solves it far better
than features of the issue text (AUC 0.86 vs 0.60), and the strongest are how fragmented the patch is
(how many hunks, how far apart) and how much code it spans ("What Makes Software Issue Resolution Tasks
Difficult for Agents?", arXiv 2608.18280). So the tier is computed from the diff between the base and
the reference commit, with the test files left out:

- files:     code files the answer changes
- hunks:     separate changed regions (``git diff -U0``)
- spread:    the largest gap, in lines, between two hunks of one file
- functions: distinct enclosing functions or classes the hunks sit in (git's hunk headers, which work
             for most languages)
- named:     whether a test file names one of those functions; if not, the agent has to trace from
             the failing test to the code that needs to change

The tier comes from a difficulty score fitted on public data, not from hand-set rules: a Rasch model on
SWE-bench Verified (500 tasks x 174 agent submissions, SWE-bench/experiments) gives each task a difficulty b,
and a regression predicts b from four features of the patch (held out, 5-fold: r = 0.47 with b, against 0.34
for the earlier hand rules):

    b_hat = -3.561 + 2.292*log1p(files) + 0.125*log1p(spread) - 0.794*named + 0.996*log1p(added)

Easy is b_hat <= -1.30 and hard is b_hat >= 1.40: the easiest and hardest 15% of Verified. For the 56 public
submissions that resolve 20-50% of Verified, real pass rates by these tiers are 0.58 / 0.40 / 0.10. A model of
ability theta passes a task with probability sigmoid(0.530 * (theta - b_hat)); theta for our student comes from
its own scored attempts (``ability``). Fit, data and caveats (Python only, scaffold mixed into theta):
research_notes/task-creation/calibration/report.md.

What the instruction shows (the failing test command, a file name) is a separate setting. It changes
which part of the work is measured (finding the place vs changing it), not the tier; see
skills/goal-coding/references/task-levels.md for what each level shows.
"""

from __future__ import annotations

import re
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

TIERS = ("easy", "medium", "hard")
MIX = {"easy": 0.15, "medium": 0.70, "hard": 0.15}
"""The share of each tier the sealed eval aims for."""

FAR = 200
WEIGHTS = {"intercept": -3.5609551435807645, "files": 2.291747702596072, "spread": 0.12488436394909054,
           "named": -0.7939298303991543, "added": 0.9960992472799457}
EASY_MAX, HARD_MIN = -1.3043754494700268, 1.4024140194020613
KAPPA = 0.5297975460914743
_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@ ?(.*)$")
_NAME = re.compile(r"(?:def|class|function|func|fn|async def|interface|struct|impl)\s+([A-Za-z_][\w]*)"
                   r"|([A-Za-z_][\w]*)\s*(?:=\s*(?:async\s*)?\(|\()")


def _git(repo: str, *args: str) -> str:
    return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, check=True).stdout


def _context_name(header: str) -> str | None:
    m = _NAME.search(header)
    return (m.group(1) or m.group(2)) if m else None


def features(repo: str, base: str, ref: str, test_files: tuple[str, ...] | list[str] = ()) -> dict[str, Any]:
    """The answer's shape: files, hunks, spread, functions and whether a test names one of them."""
    from opentrain.data.history import DOCS

    tests = set(test_files)
    diff = _git(repo, "diff", "-U0", "--no-renames", "--no-color", base, ref)
    files: set[str] = set()
    hunks = 0
    spread = 0
    names: set[str] = set()
    added = 0
    current: str | None = None
    last_end: int | None = None
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            current, last_end = None, None
            continue
        if line.startswith("+++ "):
            path = line[4:].removeprefix("b/")
            if path == "/dev/null" or path in tests or DOCS.search(path):
                current = None
            else:
                current = path
                files.add(path)
            continue
        if line.startswith("--- ") and current is None:
            # a deleted file has "+++ /dev/null": count it by its old name
            old = line[4:].removeprefix("a/")
            if old != "/dev/null" and old not in tests and not DOCS.search(old):
                files.add(old)
            continue
        if current is not None and line.startswith("+") and not line.startswith("+++"):
            added += 1
            continue
        m = _HUNK.match(line)
        if m and current is not None:
            hunks += 1
            start, count = int(m.group(1)), int(m.group(2) or "1")
            if last_end is not None:
                spread = max(spread, start - last_end)
            last_end = start + count
            name = _context_name(m.group(3))
            if name:
                names.add(name)
    named = False
    if names and tests:
        text = ""
        for rel in tests:
            try:
                text += _git(repo, "show", f"{ref}:{rel}")
            except subprocess.CalledProcessError:
                continue
        named = any(re.search(rf"\b{re.escape(n)}\b", text) for n in names)
    f = {"files": len(files), "hunks": hunks, "spread": spread, "functions": max(len(names), 1 if hunks else 0),
         "named": named, "added": added}
    f["difficulty"] = round(difficulty(f), 3)
    return f


def difficulty(f: dict[str, Any]) -> float:
    """Predicted Rasch difficulty b_hat (higher is harder), from the public fit."""
    import math

    w = WEIGHTS
    return (w["intercept"] + w["files"] * math.log1p(f["files"]) + w["spread"] * math.log1p(f["spread"])
            + w["named"] * (1.0 if f["named"] else 0.0) + w["added"] * math.log1p(f.get("added", 0)))


def pass_chance(b_hat: float, theta: float) -> float:
    """Predicted pass probability for a model of ability ``theta`` on a task of predicted difficulty ``b_hat``."""
    import math

    return 1.0 / (1.0 + math.exp(-KAPPA * (theta - b_hat)))


def ability(results: list[tuple[float, bool]]) -> float:
    """A model's ability theta from (b_hat, passed) pairs of its own scored attempts, with the task
    difficulties held fixed (maximum likelihood, by bisection on the score equation)."""
    import math

    if not results:
        raise ValueError("no scored attempts")
    lo, hi = -10.0, 10.0
    for _ in range(80):
        mid = (lo + hi) / 2
        grad = sum((1.0 if ok else 0.0) - 1.0 / (1.0 + math.exp(-KAPPA * (mid - b))) for b, ok in results)
        lo, hi = (mid, hi) if grad > 0 else (lo, mid)
    return (lo + hi) / 2


def tier(f: dict[str, Any]) -> str:
    """``easy``, ``medium`` or ``hard`` from :func:`features`, by the fitted difficulty."""
    b = f["difficulty"] if "difficulty" in f else difficulty(f)
    if b <= EASY_MAX:
        return "easy"
    if b >= HARD_MIN:
        return "hard"
    return "medium"


def tier_of(task: Any) -> str | None:
    """A stored task's tier: from its meta, else computed now (older tasks were mined without one)."""
    t = (task.meta or {}).get("tier")
    if t in TIERS:
        return t
    if task.start_patch or not Path(task.repo or "", ".git").exists():
        return None
    try:
        return tier(features(task.repo, task.base_commit, task.reference_commit, task.test_files))
    except subprocess.CalledProcessError:
        return None


def mix(state: Path) -> dict[str, Any]:
    """How many tasks of each tier the sealed eval and the training pool hold, against the target mix."""
    from opentrain.data.tasks import HeldoutStore, Store

    out: dict[str, Any] = {}
    for name, store in (("sealed", HeldoutStore(state)), ("pool", Store(state))):
        counts = Counter(tier_of(t) or "unknown" for t in store)
        out[name] = {k: counts.get(k, 0) for k in (*TIERS, "unknown")}
    n = sum(out["sealed"][k] for k in TIERS)
    out["target"] = {k: round(MIX[k] * n) for k in TIERS} if n else {}
    out["short"] = [k for k in TIERS if n and out["sealed"][k] < round(MIX[k] * n)]
    return out
