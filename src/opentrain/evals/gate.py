"""The promotion gate. The trainer proposes; the gate decides. A run cannot change it.

Default rule (plan, "Limits the engine cannot change"): the candidate is better on the goal's
objective, no held-out task regresses, and every verifier still passes its controls. "Better" is
measured on the held-out set only, never on training scores.

Objectives:
    speed  median seconds on tasks both versions pass, with pass rate not lower
    cost   median tokens on tasks both pass, with pass rate not lower
    fix    the flagged tasks now pass, pass rate not lower
    quality  the held-out pass rate rises by at least ``min_gain`` (absolute), the 95% interval of the
           paired gain (bootstrap over tasks) is above 0, and more tasks were fixed than regressed;
           coding runs and any ``custom`` goal decide this way

The pass rate is pass@1 averaged over each task's attempts (``rate``): with two attempts a task that passed once
counts 0.5, so one unlucky attempt moves the score half as much.

At a handful of sealed tasks one flaky task is a swing of many points, so under ``quality`` a regression
does not veto on its own: it is allowed only when strictly more tasks were fixed than regressed and the
gain still clears ``min_gain``. Every regression is still listed.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Any

from opentrain.evals.harness.decisions.stats import bootstrap


@dataclass(frozen=True)
class Score:
    task_id: str
    passed: bool
    seconds: float | None = None
    tokens: int | None = None
    graded: bool = True
    task_digest: str = field(default="", compare=False)
    protocol_digest: str = field(default="", compare=False)
    partial_credit: float | None = None
    end_reason: str = ""
    tool_calls: int | None = None
    assistant_turns: int | None = None
    edited: bool | None = None
    ended_done: bool | None = None
    attempts: int = 1
    """Attempts run on the task. With more than one, ``passed`` is pass@k (any graded attempt passed) and
    ``pass_frac`` the share of graded attempts that passed (pass@1 for this task)."""
    pass_frac: float | None = None
    """``graded``: False when no attempt reached a verdict about the model (the endpoint refused it, the box never
    came up). Ungraded tasks are left out of every comparison, never counted as fails."""


def rate(s: Score) -> float:
    """A task's pass@1: the share of its graded attempts that passed (1.0 or 0.0 with one attempt)."""
    return s.pass_frac if s.pass_frac is not None else float(s.passed)


SWING = 0.5
"""A task counts as fixed or regressed when its pass@1 moves by more than this: with one attempt a pass turning
into a fail; with two, 2/2 to 0/2 but not 2/2 to 1/2, which one unlucky attempt makes."""


@dataclass
class Decision:
    promote: bool
    reasons: list[str]
    regressions: list[str] = field(default_factory=list)
    fixed: list[str] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)

    def explain(self) -> str:
        head = "promoted" if self.promote else "rejected"
        return f"{head}: " + "; ".join(self.reasons)


def noise_hint(n: int, base: float, gain: float, what: str, more: str, floor: int = 0) -> str:
    """What it takes to tell a gain from noise: about how many ``what`` (per side, 95% two-sided, 80% power)
    detect a gain of this size from ``base``, or of 10 points when there is no gain to size it by."""
    from opentrain.recipes.doctor import tasks_needed

    d = min(gain if gain >= 0.05 else 0.10, 1.0 - base)
    need = max(tasks_needed(base, base + d) or 0, floor)
    size = f"need ~{need} {what} to detect a {d * 100:.0f}-point gain" if d > 0 else "nothing above it to gain"
    return f"{n} {what} compared; {size} from {base:.0%}: {more}"


def _by_id(scores: list[Score]) -> dict[str, Score]:
    return {s.task_id: s for s in scores}


def _median(xs: list[float]) -> float | None:
    return statistics.median(xs) if xs else None


def decide(
    current: list[Score] | None,
    candidate: list[Score],
    goal: str = "speed",
    *,
    allow_regressions: bool = False,
    broken_verifiers: list[str] | None = None,
    flagged: list[str] | None = None,
    min_gain: float = 0.05,
) -> Decision:
    """``current`` None means there is no live version yet; the base model's scores stand in."""
    base_graded = {s.task_id for s in current or [] if s.graded}
    lost = sorted({s.task_id for s in candidate if not s.graded} & base_graded)
    if lost:  # dropping these from both sides would hide a candidate that cannot run where the baseline could
        return Decision(False, [f"the candidate could not be run on {len(lost)} held-out tasks the baseline was "
                                "scored on; fix what stopped it (see how those attempts ended) and score it again"],
                        summary={"ungraded_for_candidate": lost})
    ungraded = sorted({s.task_id for s in [*(current or []), *candidate] if not s.graded})
    if ungraded:  # a task the baseline could not run says nothing about either: compare the rest
        candidate = [s for s in candidate if s.task_id not in ungraded]
        current = [s for s in current if s.task_id not in ungraded] if current is not None else None
    cand = _by_id(candidate)
    if broken_verifiers:
        return Decision(False, [f"{len(broken_verifiers)} verifiers failed their controls"],
                        summary={"broken_verifiers": broken_verifiers})
    if not cand:
        return Decision(False, ["no held-out scores for the candidate"])

    cur = _by_id(current or [])
    missing = sorted(set(cur) - set(cand))
    if missing:
        return Decision(False, [f"candidate was not scored on {len(missing)} held-out tasks the current version was"])
    unseen = sorted(set(cand) - set(cur))
    if cur and unseen:
        # The baseline predates these held-out tasks, so nothing says the current version would
        # fail them. Comparing only the overlap would let a candidate fail every new task.
        return Decision(False, [f"the baseline was scored before {len(unseen)} of these held-out tasks existed; "
                                "re-score the current version first"], summary={"unscored_in_baseline": unseen})

    shared = sorted(set(cur) & set(cand))
    mismatched = [t for t in shared if
                  (cur[t].task_digest and cand[t].task_digest and cur[t].task_digest != cand[t].task_digest) or
                  (cur[t].protocol_digest and cand[t].protocol_digest and cur[t].protocol_digest != cand[t].protocol_digest)]
    if mismatched:
        return Decision(False, ["tasks or evaluation settings changed; re-score base"],
                        summary={"incomparable_tasks": mismatched})
    # pass@1 per task, averaged over its attempts: the mean, not one lucky or unlucky attempt, decides
    regressions = [t for t in shared if rate(cur[t]) - rate(cand[t]) > SWING]
    fixed = [t for t in shared if rate(cand[t]) - rate(cur[t]) > SWING]
    cur_rate = sum(rate(cur[t]) for t in shared) / len(shared) if shared else None
    cand_rate = sum(rate(s) for s in cand.values()) / len(cand)
    cand_rate_shared = sum(rate(cand[t]) for t in shared) / len(shared) if shared else cand_rate

    summary: dict[str, Any] = {
        "tasks": len(cand),
        "pass_rate": round(cand_rate, 4),
        "current_pass_rate": round(cur_rate, 4) if cur_rate is not None else None,
        "fixed": len(fixed),
        "regressed": len(regressions),
    }
    reasons: list[str] = []
    ok = True
    if ungraded:
        summary["ungraded"] = len(ungraded)
        reasons.append(f"{len(ungraded)} held-out tasks left out: they did not run on one side (endpoint or box)")

    if goal == "custom":  # a goal in the person's own words: judged on the held-out pass rate
        goal = "quality"
    outweighed = goal == "quality" and len(fixed) > len(regressions)
    if regressions and not allow_regressions and not outweighed:
        ok = False
        reasons.append(f"{len(regressions)} held-out tasks regressed")
    elif regressions and outweighed and not allow_regressions:
        reasons.append(f"{len(regressions)} held-out tasks regressed, outweighed by {len(fixed)} fixed")
    if cur_rate is not None and cand_rate_shared < cur_rate:
        ok = False
        reasons.append(f"pass rate fell from {cur_rate:.0%} to {cand_rate_shared:.0%}")

    if not cur:
        reasons.append(f"first version: {cand_rate:.0%} pass on {len(cand)} held-out tasks")
        return Decision(ok and cand_rate > 0, reasons or ["no task passes"], regressions, fixed, summary)

    both = [t for t in shared if cur[t].passed and cand[t].passed]
    if goal in ("speed", "cost"):
        attr = "seconds" if goal == "speed" else "tokens"
        def measured(s: Score) -> float | None:
            v = getattr(s, attr)
            return None if v is None or (attr == "tokens" and v <= 0) else v  # 0 tokens = not reported

        # Only tasks measured on both sides, so the two medians describe the same work.
        pairs = [(measured(cur[t]), measured(cand[t])) for t in both]
        pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
        a = _median([x for x, _ in pairs])
        b = _median([y for _, y in pairs])
        summary[f"median_{attr}"] = b
        summary[f"current_median_{attr}"] = a
        if a is None or b is None:
            gained = len(fixed) > 0
            reasons.append(f"no {attr} on shared passes; " + ("more tasks pass" if gained else "nothing gained"))
        else:
            gain = (a - b) / a if a else 0.0
            summary["gain"] = round(gain, 4)
            gained = gain >= min_gain or (len(fixed) > 0 and gain >= 0)
            reasons.append(f"median {attr} {a:.4g} -> {b:.4g} ({gain:+.0%})")
        if not gained:
            ok = False
            reasons.append(f"not better on {goal}")
    elif goal == "quality":
        gain = cand_rate_shared - (cur_rate or 0.0)
        summary["gain"] = round(gain, 4)
        reasons.append(f"pass rate {cur_rate:.0%} -> {cand_rate_shared:.0%} ({gain * 100:+.0f} points, "
                       f"{len(fixed)} fixed, {len(regressions)} regressed)")
        low, high = bootstrap([rate(cand[t]) - rate(cur[t]) for t in shared])
        summary["gain_interval"] = [low, high]
        if gain < min_gain:
            ok = False
            reasons.append(f"gain under {min_gain * 100:.0f} points")
        elif low <= 0:
            ok = False
            reasons.append(f"the gain's 95% interval ({low * 100:+.0f} to {high * 100:+.0f} points) includes no gain: "
                           "it may be noise; " + noise_hint(len(shared), cur_rate or 0.0, gain, "sealed tasks",
                                                            "grow the sealed set (mine or generate more tasks)"))
    elif goal == "fix":
        targets = flagged or []
        still = [t for t in targets if t not in cand or not cand[t].passed]  # unscored counts as failing
        if not targets:
            ok = False
            reasons.append("fix goal with no flagged tasks")
        elif still:
            ok = False
            reasons.append(f"{len(still)} of {len(targets)} flagged tasks still fail")
        else:
            reasons.append(f"all {len(targets)} flagged tasks pass")
    else:
        ok = False
        reasons.append(f"unknown goal {goal!r}")

    return Decision(ok, reasons, regressions, fixed, summary)
