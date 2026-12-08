"""Each trainer's hard time limit, and whether a run fits well inside it.

A run that reaches its trainer's limit saves and stops (``checkpoints``), so nothing is lost; but a run
planned to take most of the limit was planned wrong. ``fits`` refuses one whose estimated wall clock is
over 80% of the limit, before anything is spent, and says how to make it fit.

The limits are the same knobs the trainers read: ``OT_TRAIN_TIMEOUT_S`` and ``OT_LOOP_TIMEOUT_S`` for the
Modal app's functions (``opentrain_modal``; Modal allows up to 24 hours), ``OT_MAX_HOURS`` for a RunPod
pod. Tinker and this machine have none.
"""

from __future__ import annotations

import os
from typing import Any

SHARE = 0.8
"""How much of a trainer's hard limit a planned run may take."""

MODAL_MAX_S = 24 * 3600


def _modal_knob(method: str, framework: str = "") -> tuple[str, float]:
    """The Modal function's limit knob: SFT on OpenTrain's own loop is ``train``; the sampling loops and every
    other framework's loop (TRL, ART, SkyRL) run under the loop's limit."""
    own = framework in ("", "own")
    return ("OT_TRAIN_TIMEOUT_S", 6) if method == "sft" and own else ("OT_LOOP_TIMEOUT_S", 12)


def cap_seconds(trainer: str, method: str, framework: str = "") -> float | None:
    """The hard limit, in seconds, of a run of ``method`` on ``trainer``; None when there is none."""
    if trainer == "modal":
        env, default_h = _modal_knob(method, framework)
        return float(min(MODAL_MAX_S, float(os.environ.get(env) or default_h * 3600)))
    if trainer == "runpod":
        return float(os.environ.get("OT_MAX_HOURS") or 12) * 3600
    return None


def wall_seconds(trainer: str, spec: Any) -> float | None:
    """The estimated wall clock of ``spec`` on ``trainer`` (the GPU trainers' own estimate), or None."""
    if trainer not in ("modal", "runpod"):
        return None
    from opentrain.recipes.backends.modal_backend import _rows, gpu_seconds

    seconds = gpu_seconds(spec, _rows(spec.data))
    return seconds + (300 if trainer == "runpod" else 0)  # a pod pulls a 10 GB image first


def fits(trainer: str, spec: Any) -> str | None:
    """None when the run fits its trainer's limit; otherwise what to do about it, in a sentence or two."""
    framework = getattr(spec, "framework", "") or str((getattr(spec, "extra", None) or {}).get("framework") or "")
    cap = cap_seconds(trainer, spec.method, framework)
    if not cap:
        return None
    try:
        wall = wall_seconds(trainer, spec)
    except Exception:  # noqa: BLE001 - an estimate that cannot be made is not a reason to refuse
        return None
    if wall is None or wall <= SHARE * cap:
        return None
    knob = {"modal": _modal_knob(spec.method, framework)[0], "runpod": "OT_MAX_HOURS"}[trainer]
    return (f"this run would take about {wall / 3600:.1f} h on {trainer}, over {SHARE:.0%} of its "
            f"{cap / 3600:.0f} h limit. A run that reaches the limit saves and stops, so make it fit instead: "
            f"fewer epochs, fewer rows or fewer steps; or raise the limit with {knob} "
            f"(Modal allows up to {MODAL_MAX_S // 3600} h).")
