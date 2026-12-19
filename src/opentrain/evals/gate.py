"""The promotion gate. The trainer proposes; the gate decides. A run cannot change it.

Default rule (plan, "Limits the engine cannot change"): the candidate is better on the goal's
objective and every verifier still passes its controls. Regressions follow the Trainfile's bar (below); its
default weighs them against fixes. "Better" is measured on the held-out set only, never on training scores.

Objectives:
    speed  median seconds on tasks both versions pass, with pass rate not lower
    cost   median tokens on tasks both pass, with pass rate not lower
    fix    the flagged tasks now pass, pass rate not lower
    quality  the held-out pass rate rises by at least ``rule.floor`` (0 unless the person set a size) and the exact
           paired test (a sign test on the tasks that changed: fixed against regressed) says chance alone gives a gain
           this size at most as often as the bar allows (1 time in 20 by default); coding runs and any
           ``custom`` goal decide this way

The bar is the Trainfile's (``opentrain.evals.rule``). Under ``quality`` a regression does not veto on its own:
the test weighs it against the fixes, unless the promote line says no task may regress. Under ``speed``,
``cost`` and ``fix`` any regression refuses unless the promote line allows regressions. Every regression is
still listed.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import Any

from opentrain.evals.harness.decisions.stats import paired_test


@dataclass(frozen=True)
class Score:
    task_id: str
    passed: bool
    seconds: float | None = None
    tokens: int | None = None
    graded: bool = True
    """False when the attempt never reached a verdict about the model (the endpoint refused it, the box never
    came up). Ungraded tasks are left out of every comparison, never counted as fails."""
    task_digest: str = field(default="", compare=False)
    protocol_digest: str = field(default="", compare=False)
    partial_credit: float | None = None
    end_reason: str = ""
    tool_calls: int | None = None
    assistant_turns: int | None = None
    edited: bool | None = None
    ended_done: bool | None = None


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


Z_POWER = 1.96 + 0.84
"""95% two-sided, 80% power: the usual sample-size convention, stated wherever a size is given."""


def noise_hint(n: int, base: float, gain: float, what: str, more: str, floor: int = 0,
               diffs: list[float] | None = None, usd_per_row: float | None = None) -> str:
    """What this many ``what`` can tell apart, in numbers, never a verdict: the gap the evals actually showed
    (``gain``, never replaced by another size) and about how many ``what`` would tell a gap that size from noise
    (95% two-sided, 80% power); and the smallest gap ``n`` of them can tell apart. Paired from the per-row
    differences when ``diffs`` (candidate minus base, row by row) are given, else per side from ``base``.
    ``usd_per_row``: what one more row costs both models, when known."""
    from opentrain.recipes.doctor import tasks_needed

    g = abs(gain)
    sd = statistics.pstdev(diffs) if diffs and len(diffs) > 1 else None
    pv = base * (1 - base)
    how = ("paired, from the row-by-row differences" if sd else "per side"
           + ("" if pv else ", at a 50% pass rate: the base's own rate has no spread to size it by"))
    pv = pv or 0.25
    smallest = Z_POWER * (sd / max(n, 1) ** 0.5 if sd else (2 * pv / max(n, 1)) ** 0.5)
    parts = [f"{n} {what} compared, which tell apart a gap of about {smallest * 100:.1f} points ({how}, 95%/80%)"]
    if g > 1e-9:
        need = max(math.ceil((Z_POWER * sd / g) ** 2) if sd else (tasks_needed(base, min(1.0, base + g)) or 0), floor)
        parts.append(f"the observed {g * 100:.1f}-point gap needs ~{need} {what} to detect a gap that size"
                     + (f" (~${need * usd_per_row:.2f} to score both on that many)" if usd_per_row else ""))
    elif floor:
        parts.append(f"at least {floor} are needed to decide")
    return "; ".join(parts) + f": {more}"


def _by_id(scores: list[Score]) -> dict[str, Score]:
    return {s.task_id: s for s in scores}


def _median(xs: list[float]) -> float | None:
    return statistics.median(xs) if xs else None


def decide(
    current: list[Score] | None,
    candidate: list[Score],
    goal: str = "speed",
    *,
    broken_verifiers: list[str] | None = None,
    flagged: list[str] | None = None,
    rule: Any = None,
    tries: int = 1,
    min_shared: int = 0,
) -> Decision:
    """``current`` None means there is no live version yet; the base model's scores stand in. ``rule``: the
    Trainfile's bar (``opentrain.evals.rule.Rule``). ``tries``: the versions scored on these sealed tasks in this
    chat, each one more look at them, so the chance bar is split over them (as the dataset gate does).
    ``min_shared``: fewest sealed tasks graded for both sides a comparison may be decided on."""
    from opentrain.evals.rule import Rule, luck

    rule = rule or Rule()
    min_gain = rule.min_gain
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
    regressions = [t for t in shared if cur[t].passed and not cand[t].passed]
    fixed = [t for t in shared if not cur[t].passed and cand[t].passed]
    cur_rate = sum(cur[t].passed for t in shared) / len(shared) if shared else None
    cand_rate = sum(s.passed for s in cand.values()) / len(cand)
    cand_rate_shared = sum(cand[t].passed for t in shared) / len(shared) if shared else cand_rate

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
    tries = max(1, tries)
    test = paired_test([float(cand[t].passed) for t in shared], [float(cur[t].passed) for t in shared],
                       chance=rule.bar(tries)) if shared else None
    if cur and len(shared) < min_shared:  # a handful of tasks says nothing, whichever way they went
        ok = False
        reasons.append(f"only {len(shared)} sealed tasks graded for both (need {min_shared}); "
                       + noise_hint(len(shared), cur_rate or 0.0, cand_rate_shared - (cur_rate or 0.0), "sealed tasks",
                                    "grow the sealed set (mine or generate more tasks)", floor=min_shared))
    weighed = goal == "quality" and rule.regressions != "none"
    if regressions and rule.regressions == "none":
        ok = False
        reasons.append(f"{len(regressions)} held-out tasks regressed, and the Trainfile says no task may regress")
    elif regressions and not weighed and rule.regressions != "allow":
        ok = False
        reasons.append(f"{len(regressions)} held-out tasks regressed")
    elif regressions and weighed and test and test["better"]:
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
            gained = False  # no number to compare: a speed or cost gain is not shown (more passing tasks are quality)
            reasons.append(f"no {attr} on shared passes: nothing to compare"
                           + (f" ({len(fixed)} more tasks pass: a quality change, not {goal})" if fixed else ""))
        else:
            gain = (a - b) / a if a else 0.0
            summary["gain"] = round(gain, 4)
            # faster (or cheaper) beyond chance, by the paired test on each task's own numbers; a size floor only
            # when the person set one
            faster = paired_test([-y for _, y in pairs], [-x for x, _ in pairs], chance=rule.bar(tries))
            summary.update(p=faster["p"], chance_bar=rule.bar(tries))
            gained = gain > 0 and gain >= min_gain and faster["better"]
            reasons.append(f"median {attr} {a:.4g} -> {b:.4g} ({gain:+.0%}; {luck(faster['p'])})")
        if not gained:
            ok = False
            reasons.append(f"not better on {goal}")
    elif goal == "quality":
        gain = cand_rate_shared - (cur_rate or 0.0)
        summary["gain"] = round(gain, 4)
        reasons.append(f"pass rate {cur_rate:.0%} -> {cand_rate_shared:.0%} ({gain * 100:+.0f} points, "
                       f"{len(fixed)} fixed, {len(regressions)} regressed)")
        low, high = test["interval"]
        summary.update(gain_interval=[low, high], interval_level=test["level"], p=test["p"],
                       chance_bar=rule.bar(tries), bar=rule.describe(tries, cur_rate), tries=tries,
                       min_gain=rule.floor(cur_rate),
                       verdict=rule.verdict(f"better on {len(fixed)} tasks, worse on {len(regressions)} of "
                                            f"{len(shared)}", test, tries))
        if not rule.gained(gain, cur_rate):
            ok = False
            need = rule.floor(cur_rate)
            reasons.append(f"gain under {need * 100:.3g} points" if need > 0 else "no gain")
        elif not test["better"]:
            ok = False
            reasons.append(f"{len(fixed)} fixed against {len(regressions)} regressed: {luck(test['p'])}, more often "
                           f"than the bar of {rule.needs(tries)}, so it may be noise (the gain's {test['level']:.0%} "
                           f"interval is {low * 100:+.0f} to {high * 100:+.0f} points); "
                           + noise_hint(len(shared), cur_rate or 0.0, gain, "sealed tasks",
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
