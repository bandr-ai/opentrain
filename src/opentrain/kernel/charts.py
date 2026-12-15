"""Which of a training job's numbers to chart, and where.

Nothing here is fixed. This module only *recommends*: a main chart per method, plus any warning chart whose
rule tripped. The agent sees the recommendation and every series the job reported (``job_status``) and decides
what the person sees (``job_charts``); its choice is stored on the job and wins over the recommendation.

A job's series by name: ``loss`` (its ``curve``), ``reward`` (its ``reward_curve``), and each name in its
``series`` (val_loss, kl, signal, length, solved, kept, best, candidate, or anything a script reports with an
``OPENTRAIN_METRIC name=value`` log line).
"""

from __future__ import annotations

from typing import Any

MAIN = {"sft": ["loss"], "rl": ["reward"], "rejection": ["solved"], "opd": ["kl"], "prompt": ["best"],
        "gepa": ["best"]}
"""The chart that answers "is it working?" first, per method."""

MORE = {"sft": [], "rl": ["signal", "kl", "length"], "rejection": ["reward", "kept"], "opd": ["reward"],
        "prompt": [], "gepa": []}
"""Charts worth having on the Metrics tab for that method."""

LIVE_MAX = 3


def series_of(job: dict[str, Any]) -> dict[str, list[list[float]]]:
    out: dict[str, list[list[float]]] = {}
    if job.get("curve"):
        out["loss"] = job["curve"]
    if job.get("reward_curve"):
        out["reward"] = job["reward_curve"]
    for k, v in (job.get("series") or {}).items():
        if isinstance(v, list) and v:
            out[k] = v
    return out


def method_of(job: dict[str, Any]) -> str:
    return str(job.get("method") or ("prompt" if (job.get("series") or {}).get("best") else ""))


def _ys(pts: list[list[float]]) -> list[float]:
    return [float(p[1]) for p in pts if isinstance(p, (list, tuple)) and len(p) == 2]


def warnings(job: dict[str, Any]) -> list[dict[str, str]]:
    """Signs a run is quietly failing, each naming the chart that shows it."""
    s, out = series_of(job), []
    sig = _ys(s.get("signal", []))
    if len(sig) >= 5 and sum(sig[-5:]) / 5 < 0.10:
        out.append({"chart": "signal", "why": f"only {sig[-1]:.0%} of prompts disagree between samples, so almost "
                    "nothing is being learned: the task is too easy or too hard for the model"})
    val = _ys(s.get("val_loss", []))
    if len(val) >= 4 and val[-1] > val[-2] > val[-3] and val[-1] > min(val) * 1.03:
        out.append({"chart": "loss", "why": f"validation loss has risen 3 readings in a row ({min(val):.3g} → "
                    f"{val[-1]:.3g}) while training continues: the model is starting to memorise"})
    kl = _ys(s.get("kl", []))
    if method_of(job) == "rl" and len(kl) >= 6 and kl[-1] > 3 * (sum(kl[:3]) / 3 + 1e-9) and kl[-1] > 0.05:
        out.append({"chart": "kl", "why": f"the model has moved fast from where it started (KL {kl[-1]:.3g}); "
                    "check the answers are good, not just high-scoring"})
    ln = _ys(s.get("length", []))
    if len(ln) >= 6 and ln[-1] > 1.5 * (sum(ln[:3]) / 3):
        out.append({"chart": "length", "why": f"answers are getting much longer ({ln[0]:.0f} → {ln[-1]:.0f} "
                    "tokens): it may be padding answers to win reward"})
    rw = _ys(s.get("reward", []))
    if method_of(job) == "rl" and len(rw) >= 20 and max(rw[-10:]) - min(rw[:10]) < 0.02:
        out.append({"chart": "reward", "why": "reward has not moved in 20 steps"})
    return out


def recommend(job: dict[str, Any]) -> dict[str, Any]:
    """What to show by default: the method's main chart, then any chart a warning points at."""
    have = series_of(job)
    m = method_of(job)
    main = [c for c in MAIN.get(m, ["loss", "reward"]) if c in have] or list(have)[:1]
    warn = warnings(job)
    live = list(main)
    for w in warn:
        if w["chart"] in have and w["chart"] not in live and len(live) < LIVE_MAX:
            live.append(w["chart"])
    metrics = list(dict.fromkeys(main + [c for c in MORE.get(m, []) if c in have] + list(have)))
    if "candidate" in metrics and "best" in metrics:
        metrics.remove("candidate")  # drawn as dots on the best-so-far chart
    if "val_loss" in metrics and "loss" in metrics:
        metrics.remove("val_loss")  # drawn dashed on the loss chart
    return {"live": live, "metrics": metrics, "warnings": warn}


def for_agent(job: dict[str, Any]) -> dict[str, Any] | None:
    """Every series with its first, latest and range, what is recommended, and what is shown now."""
    have = series_of(job)
    if not have:
        return None
    rows = {}
    for k, pts in have.items():
        ys = _ys(pts)
        if ys:
            rows[k] = {"points": len(ys), "first": round(ys[0], 5), "latest": round(ys[-1], 5),
                       "min": round(min(ys), 5), "max": round(max(ys), 5)}
    rec = recommend(job)
    chosen = job.get("charts") or {}
    return {"series": rows, "recommended": {"live": rec["live"], "metrics": rec["metrics"]},
            "warnings": rec["warnings"], "shown": {"live": chosen.get("live") or rec["live"],
                                                   "metrics": chosen.get("metrics") or rec["metrics"],
                                                   "chosen_by": "agent" if chosen else "recommendation"}}
