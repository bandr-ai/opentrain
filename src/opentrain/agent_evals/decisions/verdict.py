"""What a comparison means: pass, no-change, inconclusive or regression.

- ``regression``: B is worse than A and the difference survives Holm's correction.
- ``pass``: B is better and it survives, with no label regressing.
- ``no-change``: the interval of the difference sits inside +/- ``margin``: whatever changed is too small to matter.
- ``inconclusive``: neither: too few cases or too much spread to tell. Add cases or samples.

Run an A/A comparison (the same arm twice) first: it should come back no-change. If it does not, the samples
are too few or too noisy to trust any A/B verdict at this size.
"""

from __future__ import annotations

from typing import Any

ALPHA = 0.05
MARGIN = 0.1
"""A change smaller than 10 points of pass rate (per case, averaged) counts as no change."""


def one(result: dict[str, Any], *, alpha: float = ALPHA, margin: float = MARGIN) -> str:
    if not result.get("cases"):
        return "inconclusive"
    p = result.get("p_holm", result.get("p", 1.0))
    lo, hi = result.get("interval", (0.0, 0.0))
    if p < alpha and result["diff"] < 0:
        return "regression"
    if p < alpha and result["diff"] > 0:
        return "pass"
    if -margin <= lo and hi <= margin:
        return "no-change"
    return "inconclusive"


def judge(comparison: dict[str, dict[str, Any]], *, alpha: float = ALPHA, margin: float = MARGIN) -> dict[str, Any]:
    """Per label and overall. Overall is a regression if any label regresses, whatever the mean says."""
    per = {k: one(v, alpha=alpha, margin=margin) for k, v in comparison.items() if k != "overall"}
    overall = one(comparison.get("overall", {}), alpha=alpha, margin=margin)
    if any(v == "regression" for v in per.values()):
        overall = "regression"
    return {"overall": overall, "labels": per}
