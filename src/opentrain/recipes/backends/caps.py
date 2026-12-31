"""Each trainer's hard time limit, and whether a run fits well inside it.

A run that reaches its trainer's limit saves and stops (``checkpoints``), and ``resume_from`` goes on from that
save, so nothing is lost. The wall-clock estimate is a rough rule (measured about 10x off), so ``fits`` only
warns when it is over 80% of the limit, stating the limit and the estimate; it refuses only a run that could not
finish under Modal's 24 h ceiling even if the estimate were that far off (certain failure).

The limits are the same knobs the trainers read: ``OT_TRAIN_TIMEOUT_S`` and ``OT_LOOP_TIMEOUT_S`` for the
Modal app's functions (``opentrain_modal``; Modal allows up to 24 hours), ``OT_MAX_HOURS`` for a RunPod
pod, ``OPENTRAIN_COLAB_MAX_HOURS`` for a Colab session. Tinker and this machine have none.
"""

from __future__ import annotations

import os
from typing import Any

SHARE = 0.8
"""How much of a trainer's hard limit a planned run may take."""

MODAL_MAX_S = 24 * 3600

CERTAIN = 10
"""How far over Modal's ceiling the estimate must be to refuse: the estimate's own error, so a run refused
would not fit even if it were that much too high."""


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
    if trainer == "colab":
        from opentrain.recipes.backends.colab_backend import max_hours

        return max_hours() * 3600
    return None


def wall_seconds(trainer: str, spec: Any) -> tuple[float, str] | None:
    """The estimated wall clock of ``spec`` on ``trainer`` on the GPU it starts on (the trainer's own quote, a
    measured pace when there is one), and that GPU; None for a trainer without a limit."""
    if trainer not in ("modal", "runpod", "colab"):
        return None
    from opentrain.recipes.backends import colab_backend, modal_backend, runpod_backend

    q = {"modal": modal_backend, "runpod": runpod_backend, "colab": colab_backend}[trainer].quote(spec)
    return q["minutes"] * 60, q["gpus"][0]


def fits(trainer: str, spec: Any) -> tuple[str | None, str | None]:
    """``(refusal, warning)``: a refusal only when the run cannot finish on Modal at all; a warning, for the
    launch result, when it is estimated to take most of its trainer's limit. Both None when it fits."""
    framework = getattr(spec, "framework", "") or str((getattr(spec, "extra", None) or {}).get("framework") or "")
    cap = cap_seconds(trainer, spec.method, framework)
    if not cap:
        return None, None
    try:
        got = wall_seconds(trainer, spec)
    except Exception:  # noqa: BLE001 - an estimate that cannot be made is not a reason to refuse
        return None, None
    if got is None or got[0] <= SHARE * cap:
        return None, None
    wall, gpu = got
    knob = {"modal": _modal_knob(spec.method, framework)[0], "runpod": "OT_MAX_HOURS",
            "colab": "OPENTRAIN_COLAB_MAX_HOURS"}[trainer]
    if trainer == "modal" and wall > CERTAIN * MODAL_MAX_S:
        return (f"this run is estimated at about {wall / 3600:.0f} h on Modal ({gpu}), over {CERTAIN}x the "
                f"{MODAL_MAX_S // 3600} h Modal runs a function for at most"), None
    return None, (f"estimated about {wall / 3600:.1f} h on {trainer} ({gpu}; a rough estimate), over {SHARE:.0%} of "
                  f"its {cap / 3600:.0f} h limit ({knob}"
                  + (f"; Modal allows up to {MODAL_MAX_S // 3600} h" if trainer == "modal" else "")
                  + "). At the limit it saves and stops"
                  + ("; resume_from=<job> goes on from that save" if trainer == "modal" else ""))
