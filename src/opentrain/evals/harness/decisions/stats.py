"""Paired comparison of two arms across cases.

The unit is the case, not the sample: for each case and label, the arm's pass rate over its samples; the
difference B - A per case is what gets tested. A bootstrap over cases gives the interval of the mean
difference, a sign-flip permutation test gives its p-value, and Holm's correction keeps the chance of any
false "changed" across all labels at ``alpha``.
"""

from __future__ import annotations

import random
from typing import Any


def per_case(rows: list[dict[str, Any]], label: str) -> dict[str, dict[str, float]]:
    """``{case: {arm: pass rate}}`` for one label, over the samples where it applied."""
    acc: dict[str, dict[str, list[bool]]] = {}
    for r in rows:
        ok = (r.get("labels") or {}).get(label, {}).get("ok")
        if ok is None:
            continue
        acc.setdefault(r["case"], {}).setdefault(r["arm"], []).append(bool(ok))
    return {c: {a: sum(v) / len(v) for a, v in arms.items()} for c, arms in acc.items()}


def differences(rows: list[dict[str, Any]], label: str, a: str = "A", b: str = "B") -> list[float]:
    """B - A per case, for cases where the label applied under both arms."""
    return [arms[b] - arms[a] for arms in per_case(rows, label).values() if a in arms and b in arms]


def bootstrap(diffs: list[float], *, reps: int = 2000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    if not diffs:
        return 0.0, 0.0
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(rng.choice(diffs) for _ in range(n)) / n for _ in range(reps))
    lo = means[int((1 - level) / 2 * reps)]
    hi = means[min(reps - 1, int((1 + level) / 2 * reps))]
    return round(lo, 4), round(hi, 4)


def permutation_p(diffs: list[float], *, reps: int = 5000, seed: int = 0) -> float:
    """Two-sided p-value of the mean difference under random sign flips (no change between arms)."""
    if not diffs or all(d == 0 for d in diffs):
        return 1.0
    rng = random.Random(seed)
    observed = abs(sum(diffs))
    hits = sum(1 for _ in range(reps) if abs(sum(d if rng.random() < 0.5 else -d for d in diffs)) >= observed - 1e-12)
    return round((hits + 1) / (reps + 1), 4)


def holm(ps: dict[str, float]) -> dict[str, float]:
    """Holm-adjusted p-values (monotone, capped at 1)."""
    order = sorted(ps, key=ps.get)
    m, out, running = len(order), {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * ps[k]))
        out[k] = round(running, 4)
    return out


def compare(rows: list[dict[str, Any]], labels: list[str], a: str = "A", b: str = "B") -> dict[str, dict[str, Any]]:
    """Per label (and ``overall``, the mean over labels per case): cases, mean difference, interval, p, adjusted p."""
    out: dict[str, dict[str, Any]] = {}
    raw: dict[str, float] = {}
    for label in labels:
        d = differences(rows, label, a, b)
        rates = per_case(rows, label)
        out[label] = {"cases": len(d), "a": _mean([r[a] for r in rates.values() if a in r]),
                      "b": _mean([r[b] for r in rates.values() if b in r]),
                      "diff": round(_mean(d), 4), "interval": bootstrap(d), "p": permutation_p(d)}
        if d:
            raw[label] = out[label]["p"]
    for label, p in holm(raw).items():
        out[label]["p_holm"] = p
    overall = [sum(ds) / len(ds) for ds in _overall(rows, labels, a, b).values() if ds]
    out["overall"] = {"cases": len(overall), "diff": round(_mean(overall), 4), "interval": bootstrap(overall),
                      "p": permutation_p(overall)}
    out["overall"]["p_holm"] = out["overall"]["p"]
    return out


def _overall(rows: list[dict[str, Any]], labels: list[str], a: str, b: str) -> dict[str, list[float]]:
    by: dict[str, list[float]] = {}
    for label in labels:
        for case, arms in per_case(rows, label).items():
            if a in arms and b in arms:
                by.setdefault(case, []).append(arms[b] - arms[a])
    return by


def _mean(xs: list[float]) -> float:
    return round(sum(xs) / len(xs), 4) if xs else 0.0
