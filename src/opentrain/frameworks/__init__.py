"""Training frameworks: whose loop trains the model, as opposed to where it runs.

A trainer (``opentrain.backends``) is compute: Modal, RunPod, Tinker, Fireworks, this machine. A framework
is the training loop on it: OpenTrain's own (``gpu_train`` + ``algorithm``), Tinker's, Fireworks', and
later outside ones (ART, SkyRL, TRL). The two vary separately, so one framework can run on several
trainers and a trainer can host more than one framework.

Each framework module declares ``capabilities(trainer) -> Capabilities | None``: which methods its loop
runs there and which recipe options it applies. Everything that offers, checks or refuses training
reads them: ``check`` before a job is priced or launched, ``menu`` for what a model can do and where.

A framework whose loop runs outside OpenTrain's own workers adds three functions when it arrives:
``build(spec, data)`` (the pinned image, config, data and command: also the export, printed by a dry
run), ``parse(line)`` (its log lines as OpenTrain step events) and ``collect(out_dir)`` (its checkpoint
as a PEFT LoRA adapter the evaluator can score). The loops registered today run inside OpenTrain's
workers, which already do all three.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from ..plugs import RECIPE_OPTIONS, Capabilities, TrainSpec

FRAMEWORKS = ("own", "tinker", "fireworks")
"""Registered frameworks, each a module here with ``capabilities(trainer)``."""

NATIVE = {"modal": "own", "runpod": "own", "local": "own", "tinker": "tinker", "fireworks": "fireworks"}
"""The framework a trainer runs when a job names none."""

TRAINERS = tuple(NATIVE)

HARBOR_OPTIONS = ("lora_target",)
"""What RL on Harbor tasks applies: the reward is the task's verifier, so the sampling options do not apply."""


def framework_of(spec: TrainSpec, trainer: str) -> str:
    return spec.framework or NATIVE.get(trainer, "own")


def capabilities(framework: str, trainer: str) -> Capabilities | None:
    """What ``framework`` runs on ``trainer``; None when it does not run there at all."""
    if framework not in FRAMEWORKS:
        raise ValueError(f"no training framework {framework!r}; known: {', '.join(FRAMEWORKS)}")
    return import_module(f"{__name__}.{framework}").capabilities(trainer)


def everywhere() -> list[Capabilities]:
    """Every framework on every trainer it runs on."""
    return [c for f in FRAMEWORKS for t in TRAINERS if (c := capabilities(f, t)) is not None]


def _set(value: Any) -> bool:
    """A recipe option counts as asked for unless it is left at its off value."""
    return value not in (None, False, "", 0, "all")


def where(method: str) -> list[str]:
    """``framework@trainer`` pairs that run ``method``, for refusals that say where to go instead."""
    return [f"{c.framework}@{c.trainer}" if c.framework != NATIVE.get(c.trainer) else c.trainer
            for c in everywhere() if method in c.methods]


def check(spec: TrainSpec, trainer: str) -> Capabilities:
    """Refuse a job the framework's loop would not run as asked, before anything is priced or billed:
    a method it does not have, or a recipe option it would not apply."""
    name = framework_of(spec, trainer)
    cap = capabilities(name, trainer)
    who = f"trainer {trainer}" if name == NATIVE.get(trainer) else f"framework {name} on trainer {trainer}"
    if cap is None:
        raise ValueError(f"framework {name} does not run on trainer {trainer}")
    if spec.method not in cap.methods:
        raise ValueError(f"{who} runs {', '.join(cap.methods)}, not {spec.method}; "
                         f"{spec.method} runs on: {', '.join(where(spec.method)) or 'none yet'}")
    env = (spec.extra or {}).get("environment")
    if env not in (None, "", "prompts", "harbor"):
        raise ValueError(f"environment {env!r}: use prompts (graded prompts) or harbor (task folders)")
    if env == "harbor" and spec.method not in cap.harbor:
        there = [c.trainer for c in everywhere() if spec.method in c.harbor]
        raise ValueError(f"{who} does not run {spec.method} on Harbor tasks; it runs there on: "
                         f"{', '.join(there) or 'none yet'}")
    applied = HARBOR_OPTIONS if env == "harbor" else cap.options.get(spec.method, ())
    bad = [k for k in RECIPE_OPTIONS if _set((spec.extra or {}).get(k)) and k not in applied]
    if bad:
        elsewhere = [w for w in where(spec.method) if _applies(w, spec.method, bad)]
        raise ValueError(f"{who} does not apply {', '.join(bad)} for {spec.method}"
                         + (f" (it applies {', '.join(applied)})" if applied else "")
                         + ("; leave it out, or train where it applies: " + ", ".join(elsewhere) if elsewhere else
                            f"; leave it out (no trainer applies it for {spec.method})"))
    return cap


def _applies(pair: str, method: str, keys: list[str]) -> bool:
    framework, _, trainer = pair.partition("@") if "@" in pair else (NATIVE.get(pair, "own"), "@", pair)
    cap = capabilities(framework, trainer)
    return bool(cap) and all(k in cap.options.get(method, ()) for k in keys)


def menu(base_model: str | None = None) -> list[dict[str, Any]]:
    """What can train ``base_model`` and how: one entry per framework and trainer, limited to the trainers
    the model catalog lists for it (any trainer for a model the catalog does not know)."""
    from ..models import get as model

    m = model(base_model) if base_model else None
    allowed = set(m.trainers) if m else set(TRAINERS)
    return [c.public() for c in everywhere() if c.trainer in allowed]
