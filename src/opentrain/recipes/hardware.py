"""Which GPU to train on: the one cheapest to finish, not the cheapest per hour.

A GPU that costs twice as much per hour and trains three times as fast is cheaper and sooner. For each GPU the
trainer offers, this works out minutes and dollars to finish the run, start-up included: from a smoke run's
measured seconds per step when there is one, else from the trainer's own throughput estimate. All of it is an
estimate and says so; the speeds between GPUs are rules of thumb for LoRA on one GPU, the start-up minutes a
typical wait for a free GPU plus loading the model.
"""

from __future__ import annotations

from typing import Any

SPEED = {"L4": 0.45, "A10": 0.55, "L40S": 1.0, "A100-80GB": 1.35, "H100": 2.1, "H200": 2.4, "B200": 3.3}
"""Training speed relative to an L40S (rules of thumb)."""

PEAK_TFLOPS = {"T4": 65, "L4": 121, "A10": 125, "A100-40GB": 312, "A100-80GB": 312, "L40S": 362, "H100": 989,
               "H200": 989, "B200": 2250}
"""Vendor peak dense bf16 (fp16 for the T4) tensor throughput, TFLOPS: the ceiling a run's use of the GPU is read
against (``utilization``). Approximate; what matters is the order of magnitude."""

def flops_per_token(trainable_share: float | None = None, checkpointing: bool | None = None) -> float:
    """Training compute per token per active parameter: forward 2 and backward through the activations 2, plus
    the weight gradients for the share of parameters that train (2 x share: ~0 for LoRA, 2 for a full fine-tune)
    and one more forward when activations are recomputed (gradient checkpointing). Unknown: LoRA with
    checkpointing, OpenTrain's own default."""
    share = 0.0 if trainable_share is None else max(0.0, min(1.0, float(trainable_share)))
    return 4.0 + 2.0 * share + (2.0 if checkpointing is None or checkpointing else 0.0)


def utilization(active_b: float | None, tokens_per_s: float | None, gpu: str | None,
                trainable_share: float | None = None, checkpointing: bool | None = None,
                devices: int = 1) -> float | None:
    """The share of the GPUs' peak compute a training run uses: ``k * N * tokens/s / (peak * devices)``, with
    ``k`` from what the run measured of itself (``flops_per_token``). Needs only the model's active parameters,
    the GPU and the measured real-token rate, so it reads the same for any model, method or loop. None when any
    is unknown."""
    peak = PEAK_TFLOPS.get(gpu_key(gpu) or "") if gpu else None
    if not (active_b and tokens_per_s and peak):
        return None
    k = flops_per_token(trainable_share, checkpointing)
    return round(k * active_b * 1e9 * tokens_per_s / (peak * 1e12 * max(1, int(devices or 1))), 4)


STARTUP_MIN = {"L4": 2, "A10": 2, "L40S": 2, "A100-80GB": 3, "H100": 3, "H200": 5, "B200": 8}
"""Typical minutes to get the GPU and load the model (queue plus cold start); rarer GPUs wait longer."""

LONG_RUN_MIN = 30
"""Runs longer than this get a cheapest and a fastest option in the plan, for the person to pick."""


def options(base_model: str, method: str, seconds: float, *, measured_on: str | None = None,
            sec_per_step: float | None = None, steps: int | None = None, teacher: str | None = None,
            gpus: list[str] | None = None, setup_s: float = 0.0, basis: str | None = None) -> list[dict[str, Any]]:
    """For each GPU Modal offers this run: ``{gpu, minutes, usd, startup_min, basis}``, cheapest first.

    ``seconds``: the trainer's estimate of the run's steps on its first-choice GPU; ``setup_s``: loading before
    the first step, the same on every GPU. With a smoke run's ``sec_per_step`` on ``measured_on`` and the run's
    ``steps``, the measurement replaces the estimate. ``gpus``: the job's own list (else the trainer's)."""
    from opentrain.recipes.backends.modal_backend import loop_gpu, rate, train_gpu

    gpus = gpus or (train_gpu(base_model) if method == "sft" else loop_gpu(base_model, method, teacher))
    base = gpu_key(measured_on) or gpus[0]
    if sec_per_step and steps:
        run_s, basis = sec_per_step * steps, f"measured {sec_per_step} s/step on {base}"
    else:
        run_s, basis = seconds, basis or "the trainer's throughput estimate"
    out = []
    for g in gpus:
        s = run_s * SPEED.get(base, 1.0) / SPEED.get(g, 1.0) + setup_s + STARTUP_MIN.get(g, 3) * 60
        out.append({"gpu": g, "minutes": round(s / 60, 1), "usd": round(s * rate(g), 2),
                    "startup_min": STARTUP_MIN.get(g, 3), "basis": basis})
    return sorted(out, key=lambda o: (o["usd"], o["minutes"]))


def gpu_key(name: str | None) -> str | None:
    """``NVIDIA H100 80GB HBM3`` or ``A100-SXM4-80GB`` as the name in ``SPEED`` (``H100``, ``A100-80GB``)."""
    if not name:
        return None
    n = name.upper().replace(" ", "-")
    if "A100" in n:
        return "A100-80GB"
    return next((k for k in sorted(SPEED, key=len, reverse=True) if k.upper() in n), None)


def pick(opts: list[dict[str, Any]], max_minutes: float | None = None) -> dict[str, Any] | None:
    """The cheapest option that finishes within ``max_minutes`` (the person's time), else the fastest."""
    if not opts:
        return None
    fits = [o for o in opts if max_minutes is None or o["minutes"] <= max_minutes]
    return min(fits, key=lambda o: (o["usd"], o["minutes"])) if fits else min(opts, key=lambda o: o["minutes"])


def preflight(opts: list[dict[str, Any]]) -> str | None:
    """A line for the plan step's pre-flight note when the run is long enough for the choice to matter."""
    if not opts:
        return None
    cheap, fast = min(opts, key=lambda o: (o["usd"], o["minutes"])), min(opts, key=lambda o: o["minutes"])
    if fast["minutes"] <= LONG_RUN_MIN and cheap["minutes"] <= LONG_RUN_MIN:
        return None
    line = f"cheapest {cheap['gpu']}: ~{cheap['minutes']:.0f} min, ${cheap['usd']:.2f}"
    if fast["gpu"] != cheap["gpu"]:
        line += f"; fastest {fast['gpu']}: ~{fast['minutes']:.0f} min, ${fast['usd']:.2f}"
    return line + f" (estimates, start-up included; {cheap['basis']})"
