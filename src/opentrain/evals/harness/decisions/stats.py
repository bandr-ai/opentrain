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


# ---------------------------------------------------------------------- the gate's paired test
#
# The gate asks one question of two models scored on the same rows: is the candidate better, by more than
# chance gives? Pass/fail rows are tested exactly (a sign test on the rows that changed: McNemar's exact
# test), and continuous scores by an exact or many-draw sign-flip permutation test of the mean difference.
# Both are one-sided ("better", not "different") and hold at any number of rows, where a percentile bootstrap
# is too narrow at a few dozen. The interval comes from the same test (two-sided at 1 - 2 * chance), so it
# leaves out 0 exactly when the test passes.

EXACT_FLIPS = 16
"""Nonzero differences up to which the permutation test enumerates every sign flip instead of drawing them."""
FLIP_DRAWS = 20000


def is_binary(*scores: list[float]) -> bool:
    """Whether every score is a plain pass (1) or fail (0)."""
    return all(s in (0, 1, 0.0, 1.0, True, False) for xs in scores for s in xs)


def sign_p(fixed: int, regressed: int) -> float:
    """One-sided exact p of McNemar's test: the chance of ``fixed`` or more of the changed rows going the
    candidate's way if each changed row were a coin flip."""
    from math import comb

    k = fixed + regressed
    if k == 0:
        return 1.0
    return sum(comb(k, i) for i in range(fixed, k + 1)) / 2 ** k


def _upper_tail(k: int, n: int, p: float) -> float:
    from math import comb

    return sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


def clopper_pearson(k: int, n: int, chance: float) -> tuple[float, float]:
    """The exact interval of a binomial proportion, each tail ``chance`` (bisection on the binomial tails)."""
    if n == 0:
        return 0.0, 1.0

    def solve(f: Any, target: float) -> float:
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if f(mid) < target:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    low = 0.0 if k == 0 else solve(lambda p: _upper_tail(k, n, p), chance)  # P(X >= k | p) rises with p
    high = 1.0 if k == n else solve(lambda p: 1 - _upper_tail(k + 1, n, p), 1 - chance)  # P(X <= k | p) falls
    return low, high


def flip_p(diffs: list[float], *, draws: int = FLIP_DRAWS, seed: int = 0) -> float:
    """One-sided p of the mean difference under random sign flips: exact up to ``EXACT_FLIPS`` nonzero rows."""
    nz = [d for d in diffs if abs(d) > 1e-12]
    if not nz:
        return 1.0
    observed = sum(nz) - 1e-9
    if len(nz) <= EXACT_FLIPS:
        sums = [0.0]
        for d in nz:
            sums = [s + d for s in sums] + [s - d for s in sums]
        return sum(1 for s in sums if s >= observed) / len(sums)
    rng = random.Random(seed)
    hits = sum(1 for _ in range(draws) if sum(d if rng.random() < 0.5 else -d for d in nz) >= observed)
    return (hits + 1) / (draws + 1)


def _t_quantile(q: float, df: int) -> float:
    """Student's t quantile (bisection on its CDF via the regularized incomplete beta)."""
    from math import exp, lgamma, log

    def betainc(a: float, b: float, x: float) -> float:
        if x <= 0 or x >= 1:
            return 0.0 if x <= 0 else 1.0
        if x > (a + 1) / (a + b + 2):
            return 1 - betainc(b, a, 1 - x)
        front = exp(lgamma(a + b) - lgamma(a) - lgamma(b) + a * log(x) + b * log(1 - x)) / a
        c, d, f = 1.0, 1 - (a + b) * x / (a + 1), 0.0
        d = 1 / (d if abs(d) > 1e-30 else 1e-30)
        f = d
        for m in range(1, 200):
            for num in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
                        -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
                d = 1 + num * d
                d = 1 / (d if abs(d) > 1e-30 else 1e-30)
                c = 1 + num / c if abs(1 + num / c) > 1e-30 else 1e-30
                f *= c * d
        return front * f

    def cdf(t: float) -> float:
        tail = 0.5 * betainc(df / 2, 0.5, df / (df + t * t))
        return 1 - tail if t > 0 else tail

    lo, hi = -1e3, 1e3
    for _ in range(100):
        mid = (lo + hi) / 2
        if cdf(mid) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def paired_test(cand: list[float], base: list[float], *, chance: float = 0.05) -> dict[str, Any]:
    """Is ``cand`` better than ``base`` on the same rows (paired, in order), by more than ``chance`` allows?

    ``{"kind": "pass/fail" | "scores", "rows", "fixed", "regressed", "gain", "p", "interval", "level",
    "better"}``: ``p`` is the one-sided chance of a gain this size or larger if the two were the same; ``better``
    is ``p <= chance``; ``interval`` is the gain's two-sided interval at ``level`` = 1 - 2 * chance (its low end
    is above 0 exactly when ``better``, for pass/fail rows)."""
    n = len(cand)
    diffs = [float(c) - float(b) for c, b in zip(cand, base)]
    fixed = sum(1 for d in diffs if d > 1e-12)
    regressed = sum(1 for d in diffs if d < -1e-12)
    gain = sum(diffs) / n if n else 0.0
    binary = is_binary(cand, base)
    if not n:
        p, interval = 1.0, (0.0, 0.0)
    elif binary:
        p = sign_p(fixed, regressed)
        k = fixed + regressed
        lo, hi = clopper_pearson(fixed, k, chance)
        # the low end from the exact test (above 0 exactly when it passes); the high end also from Agresti-Min's
        # interval, which counts the chance that more rows would have changed: no change seen on a few rows is
        # never read as "no gain is possible"
        z = _t_quantile(1 - chance, 10 ** 6)
        am = (fixed - regressed) / (n + 2)
        am_se = (((fixed + 0.5) + (regressed + 0.5) - (fixed - regressed) ** 2 / (n + 2)) ** 0.5) / (n + 2)
        interval = ((k * (2 * lo - 1) / n) if k else min(0.0, am - z * am_se),
                    min(1.0, max(k * (2 * hi - 1) / n if k else 0.0, am + z * am_se)))
    else:
        p = flip_p(diffs)
        t = _t_quantile(1 - chance, max(1, n - 1))
        spread = sum((d - gain) ** 2 for d in diffs)
        low_half = t * (spread / (n - 1)) ** 0.5 / n ** 0.5 if n > 1 else float("inf")
        high_half = t * ((spread + 1) / (n + 1)) ** 0.5 / n ** 0.5  # leans wide, as above
        interval = (max(-1.0, gain - low_half), min(1.0, gain + max(low_half, high_half)))
    return {"kind": "pass/fail" if binary else "scores", "rows": n, "fixed": fixed, "regressed": regressed,
            "gain": round(gain, 4), "p": round(p, 4), "interval": (round(interval[0], 4), round(interval[1], 4)),
            "level": round(1 - 2 * chance, 4), "better": n > 0 and p <= chance}


def one_in(p: float) -> str:
    """A chance in plain words: 0.04 -> 'about 1 time in 25'."""
    if p >= 0.5:
        return "about half the time or more"
    if p <= 0:
        return "essentially never"
    k = 1 / p
    k = round(k) if k < 20 else (round(k / 5) * 5 if k < 100 else round(k, -1) if k < 1000 else round(k, -2))
    return f"about 1 time in {int(k)}"
