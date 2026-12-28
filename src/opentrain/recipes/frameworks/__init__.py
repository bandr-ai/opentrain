"""Training frameworks: whose loop trains the model, as opposed to where it runs.

A trainer (``opentrain.recipes.backends``) is compute: Modal, RunPod, Tinker, Fireworks, this machine. A framework
is the training loop on it: OpenTrain's own (``gpu_train`` + ``algorithm``), Tinker's, Fireworks', and
outside ones (TRL, ART, SkyRL) that run on a Modal GPU. The two vary separately, so one framework can run
on several trainers and a trainer can host more than one framework. A job names its framework with
``TrainSpec.framework`` (or ``extra["framework"]``, or the Trainfile's ``framework`` line); left empty, the
trainer's default runs (``DEFAULT``: Unsloth on Modal wherever it runs the job as asked, ``default_for``), else its
own loop.

Each framework module declares ``capabilities(trainer) -> Capabilities | None``: which methods its loop
runs there and which recipe options it applies. Everything that offers, checks or refuses training
reads them: ``check`` before a job is priced or launched.

A framework whose loop runs outside OpenTrain's own workers (``remote.External``) also gives
``build(spec)`` (the pinned image, GPU, runner and settings: printed by a dry run), ``parse(line)`` (its
own log lines as OpenTrain events) and a runner script (``frameworks/runners``) that drives the
framework's real Python API on the GPU and leaves a PEFT LoRA adapter the evaluator and vLLM serve.
"""

from __future__ import annotations

from dataclasses import replace
from importlib import import_module
from pathlib import Path
from typing import Any

from opentrain.kernel.plugs import RECIPE_OPTIONS, Capabilities, TrainSpec

FRAMEWORKS = ("own", "tinker", "river", "fireworks", "trl", "unsloth", "art", "skyrl")
"""Registered frameworks, each a module here with ``capabilities(trainer)``."""

NATIVE = {"modal": "own", "runpod": "own", "local": "own", "tinker": "tinker", "river": "river",
          "fireworks": "fireworks"}
"""The framework a trainer runs when a job names none."""

TRAINERS = tuple(NATIVE)

ATTEMPT_OPTIONS = ("lora_target",)
"""What an RL update from scored attempts applies: the reward is each task's tests, so the sampling options do not."""


def known() -> tuple[str, ...]:
    """Every framework a job may name: the built-in ones, then the researched specs (``specs``)."""
    from opentrain.recipes.frameworks import specs

    return FRAMEWORKS + tuple(n for n in specs.names() if n not in FRAMEWORKS)


def _spec(name: str):
    from opentrain.recipes.frameworks import specs

    return specs.load(name) if name not in FRAMEWORKS else None


def framework_of(spec: TrainSpec, trainer: str) -> str:
    return named(spec) or NATIVE.get(trainer, "own")


def named(spec: TrainSpec) -> str:
    """The framework the job (or its recipe) names; empty when it names none."""
    return spec.framework or str((spec.extra or {}).get("framework") or "")


DEFAULT = {"modal": "unsloth"}
"""The framework a trainer runs a job on when the job names none, wherever that framework runs the job as asked
(``default_for``): Unsloth's loader and kernels (unsloth.ai/docs: ~1.5x faster and ~50% less memory than Flash
Attention 2 for LoRA) under the same TRL trainers and recipe settings. Anywhere else, and as the fallback when it
fails before its first step (``modal_backend.run``), the trainer's own loop."""

OWN_FIRST = {"opd": "own loop: it samples with vLLM, can score the student's answers once, measures the teacher's match "
                    "and stops on collapse"}
"""Methods a trainer's own loop runs by default even where ``DEFAULT`` could, and why; naming the framework picks it."""

OWN_OPD = ("advantage_clip", "stop_on_collapse", "rollouts_from")
"""Distillation settings only OpenTrain's own loops apply (``defaults.OPD_LOOP``), beside fixed ``rollouts``."""

FALLBACK_KEY = "framework_fallback"
"""The job field that records a default framework that failed before training and the loop that ran instead."""


def default_for(spec: TrainSpec, trainer: str, rows: list[dict[str, Any]] | None = None,
                jobs: list[dict[str, Any]] | None = None) -> tuple[str, str]:
    """``(framework, why)`` for a job that names no framework: ``DEFAULT[trainer]`` when its capabilities cover the
    method and every recipe option the job sets (``check``), else the trainer's own loop, with the reason. Also the
    own loop for what only it runs: weighted transcripts (agent RL), whole sessions and masked turns, ``own_loop``,
    and for a resume, the loop that made the saves. ``jobs``: this project's job records; a model the default
    failed to start on here before (``FALLBACK_KEY``) stays on the own loop."""
    native = NATIVE.get(trainer, "own")
    pick = DEFAULT.get(trainer)
    if not pick or pick == native:
        return native, ""
    extra = spec.extra or {}
    if extra.get("own_loop"):
        return native, "own loop: the job asks for OpenTrain's loop"
    if spec.method in OWN_FIRST and not extra.get("resume_from"):  # a resume stays with the loop that made its saves
        return native, OWN_FIRST[spec.method]
    if rows and any("advantage" in r for r in rows):
        return native, "own loop: weighted transcripts (agent RL) train only there"
    from opentrain.recipes.backends import trains_whole_sessions, whole_session

    if (rows and not trains_whole_sessions(trainer, pick) and trains_whole_sessions(trainer, native)
            and any(whole_session(r) for r in rows)):
        return native, (f"own loop: these rows are whole sessions or have turns marked train: false, and {pick} would "
                        "train those turns and cut long sessions short")
    if extra.get("resume_from"):
        before = next((j for j in jobs or [] if j.get("job_id") == extra["resume_from"]), None)
        was = str((before or {}).get("framework") or native)
        return (was, f"{was}: the loop that made the saves it resumes from")
    for j in jobs or []:
        fb = j.get(FALLBACK_KEY) or {}
        if fb.get("from") == pick and (j.get("spec") or {}).get("base_model") == spec.base_model:
            return native, (f"own loop: {pick} failed before training on {spec.base_model} earlier in this project "
                            f"({fb.get('error') or 'see job ' + str(j.get('job_id'))})")
    try:
        check(replace(spec, framework=pick), trainer)
    except ValueError as exc:
        return native, f"own loop: {pick} does not run this job as asked ({exc})"
    # The maintained framework is the default wherever it runs the job; the time against the own loop is said, so
    # a person or agent who wants the shorter start on a tiny job names `own_loop` (or another framework).
    sooner, how = _sooner(spec, rows, jobs, pick, native)
    note = "" if sooner else f"; {native} loop would finish sooner here (framework own_loop to use it)"
    return pick, f"{pick} (default): it runs {spec.method} on {trainer} with the recipe's settings; {how}{note}"


START_EXTRA_S = {"unsloth": 230.0}
"""Seconds a framework spends before its first step beyond the own loop's (Unsloth compiles its kernels): measured on
Qwen3.5-4B SFT on an H100 (292 s against 65 s). A rule of thumb; this project's own jobs replace it (``_measured``)."""

SPEEDUP = {"unsloth": 1.5}
"""Training speed against the own loop once both run, from the framework's docs (Unsloth: ~1.5x for LoRA; one
measured smoke run gave 3x). A rule of thumb; this project's own jobs replace it."""


def _measured(jobs: list[dict[str, Any]] | None, spec: TrainSpec, framework: str) -> tuple[float, float] | None:
    """``(seconds before the first step, tokens per second)`` from this project's newest finished job of this
    framework, model and method that logged its clock; None when it has none."""
    for j in reversed(jobs or []):
        s, clock = j.get("spec") or {}, ((j.get("runtime") or {}).get("clock") or {})
        if (j.get("framework") or "own") != framework or s.get("base_model") != spec.base_model \
                or (s.get("method") or "sft") != spec.method or not clock.get("first") or not clock.get("last"):
            continue
        (t0, _, n0), (t1, _, n1) = clock["first"], clock["last"]
        if t1 > t0 and n1 > n0:
            return float(t0), (n1 - n0) / (t1 - t0)
    return None


def _sooner(spec: TrainSpec, rows: list[dict[str, Any]] | None, jobs: list[dict[str, Any]] | None,
            pick: str, native: str) -> tuple[bool, str]:
    """Whether ``pick`` finishes this job before the own loop: its extra start against the training time it saves.
    Both from this project's jobs when it has run each (the newest of each), else the rules of thumb above. No rows
    to size the job: the own loop, whose start is short."""
    from opentrain.recipes.backends.modal_backend import _rows, breakdown, sft_tokens

    if rows is None and spec.data and Path(spec.data).is_file():
        rows = _rows(Path(spec.data))
    if not rows:
        return False, "no data to size the job, and the own loop starts sooner"

    mine, theirs = _measured(jobs, spec, native), _measured(jobs, spec, pick)
    if mine and theirs:
        tokens = sft_tokens(rows, spec.max_tokens)[0] * max(1, int(spec.epochs or 1))
        own_s, pick_s = mine[0] + tokens / mine[1], theirs[0] + tokens / theirs[1]
        src = "measured in this project"
    else:
        b = breakdown(spec, rows)
        work = float(b["train_s"] + b["sample_s"])
        own_s, pick_s = work, START_EXTRA_S.get(pick, 0.0) + work / SPEEDUP.get(pick, 1.0)
        src = "rule of thumb until this project has run both"
    return pick_s < own_s, (f"about {pick_s / 60:.1f} min with {pick} against {own_s / 60:.1f} min with the own "
                            f"loop, {src}")


def resolved(spec: TrainSpec, trainer: str, rows: list[dict[str, Any]] | None = None,
             jobs: list[dict[str, Any]] | None = None) -> tuple[TrainSpec, dict[str, Any]]:
    """``spec`` with its framework settled, and ``{name, default, why}``: the one it names, else ``default_for``'s.
    A default is written into the spec (``framework``, ``extra.framework_default``), so the launch, the worker and
    the job record all run and say the same loop."""
    if name := named(spec):
        return spec, {"name": name, "default": False, "why": "named by the job or its recipe"}
    name, why = default_for(spec, trainer, rows, jobs)
    if name == NATIVE.get(trainer, "own"):
        return spec, {"name": name, "default": True, "why": why or "the trainer's own loop"}
    return (replace(spec, framework=name, extra={**(spec.extra or {}), "framework_default": why}),
            {"name": name, "default": True, "why": why})


def chosen_by_default(spec: TrainSpec) -> bool:
    return bool((spec.extra or {}).get("framework_default"))


def external(name: str):
    """The ``External`` description of a framework that runs its own loop on a GPU, or None for the loops
    that run inside OpenTrain's workers."""
    if name in FRAMEWORKS:
        return getattr(import_module(f"{__name__}.{name}"), "FRAMEWORK", None)
    if sp := _spec(name):
        return sp.external()
    raise ValueError(f"no training framework {name!r}; known: {', '.join(known())}")


# Settings every run on Modal reads, whatever framework trains: its own package versions (``packages``, a list
# of exact pins, checked with the resolver before the run starts) and the kernel check (``kernels``: off, refresh).
EVERY_RUN = {"modal": ("packages", "kernels")}


def split_choice(extra: dict[str, Any] | None, default: str = "") -> tuple[str, dict[str, Any]]:
    """``(framework, extra without it)``: a tool call may name the framework among its settings."""
    extra = dict(extra or {})
    return str(extra.pop("framework", "") or default or ""), extra


def capabilities(framework: str, trainer: str) -> Capabilities | None:
    """What ``framework`` runs on ``trainer``; None when it does not run there at all."""
    if framework in FRAMEWORKS:
        cap = import_module(f"{__name__}.{framework}").capabilities(trainer)
    elif sp := _spec(framework):
        cap = sp.external().capabilities(trainer)
    else:
        raise ValueError(f"no training framework {framework!r}; known: {', '.join(known())}")
    if cap is None or not (every := EVERY_RUN.get(trainer)):
        return cap
    return replace(cap, options={m: tuple(dict.fromkeys((*cap.options.get(m, ()), *every))) for m in cap.methods})


def everywhere() -> list[Capabilities]:
    """Every framework on every trainer it runs on."""
    return [c for f in known() for t in TRAINERS if (c := capabilities(f, t)) is not None]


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
    if env not in (None, "", "prompts", "attempts"):
        raise ValueError(f"environment {env!r}: use prompts (graded prompts) or attempts (scored attempts at coding "
                         "tasks, rl_update)")
    if env == "attempts" and spec.method not in cap.attempts:
        there = [f"{c.framework}@{c.trainer}" if c.framework != NATIVE.get(c.trainer) else c.trainer
                 for c in everywhere() if spec.method in c.attempts]
        raise ValueError(f"{who} does not run {spec.method} from scored attempts; it runs there on: "
                         f"{', '.join(there) or 'none yet'}")
    ext = external(name) if (spec.extra or {}).get("resume_from") else None
    if ext is not None and not ext.resumes:
        raise ValueError(f"{who} makes no saves to go on from, so it cannot resume "
                         f"{spec.extra['resume_from']}: leave resume_from out to train from the start, or resume "
                         "where saves are kept: " + ", ".join(f"{c.framework}@{c.trainer}" for c in everywhere()
                                                              if c.trainer == "modal" and _resumes(c.framework)))
    if start := (spec.extra or {}).get("init_from"):
        if trainer != "modal":
            raise ValueError(f"trainer {trainer} cannot start from an earlier version ({start}): that runs on modal")
        begins = external(name)
        if begins is not None and not begins.starts:
            raise ValueError(f"{who} trains from the base model only, so it cannot go on from {start}: leave framework "
                             "out (unsloth, or OpenTrain's own loop)")
    if spec.method == "opd":
        extra, loop = spec.extra or {}, external(name)
        if (how := extra.get("rollouts")) not in (None, "", "fixed", "fresh"):
            raise ValueError(f"rollouts {how!r}: fixed (the starting student's answers, scored once) or fresh (sampled "
                             "again at every step)")
        theirs = [k for k in OWN_OPD if extra.get(k) is not None] + (["rollouts fixed"] if how == "fixed" else [])
        if loop is not None and theirs:
            raise ValueError(f"{who} samples fresh answers at every step and does not apply {', '.join(theirs)}: leave "
                             "framework out for OpenTrain's own loop, or leave the setting out")
        if extra.get("rollouts_from") and trainer != "modal":
            raise ValueError(f"trainer {trainer} cannot read the answers another run kept (rollouts_from): that runs on "
                             "modal")
        if extra.get("rollouts_from") and how == "fresh":
            raise ValueError("rollouts_from trains on answers an earlier run kept, so rollouts cannot be fresh")
    applied = ATTEMPT_OPTIONS if env == "attempts" else cap.options.get(spec.method, ())
    bad = [k for k in RECIPE_OPTIONS if _set((spec.extra or {}).get(k)) and k not in applied]
    if bad:
        elsewhere = [w for w in where(spec.method) if _applies(w, spec.method, bad)]
        raise ValueError(f"{who} does not apply {', '.join(bad)} for {spec.method}"
                         + (f" (it applies {', '.join(applied)})" if applied else "")
                         + ("; leave it out, or train where it applies: " + ", ".join(elsewhere) if elsewhere else
                            f"; leave it out (no trainer applies it for {spec.method})"))
    from opentrain.recipes.backends.runtime import TUNING, tuning_problem

    if bad := [w for k in TUNING if (w := tuning_problem(k, (spec.extra or {}).get(k)))]:
        raise ValueError(f"{who}: " + "; ".join(bad))
    if _set((spec.extra or {}).get("lora_target")):
        _, why = lora_target_fit(spec.extra["lora_target"], name)
        if why:
            raise ValueError(f"{who}: {why}")
    return cap


SWITCHED = ("tinker", "river")
"""Loops that train LoRA by switches (attention, MLP, the output layer), not by module names."""


def lora_target_fit(value: Any, framework: str) -> tuple[Any, str | None]:
    """What ``framework``'s loop trains for ``extra.lora_target``, and why it cannot (None when it can): PEFT loops
    take all, attention or a list of module names as they are; a switch loop (Tinker, River) maps a list to its nearest
    switches, and refuses a module no switch covers."""
    from opentrain.recipes.backends.gpu_train import lora_switches, lora_target_of

    t = lora_target_of(value)
    if t is None:
        return None, "lora_target is all, attention or a list of module names (PEFT's target_modules)"
    if framework not in SWITCHED or not isinstance(t, list):
        return t, None
    sw = lora_switches(t)
    if sw is None:
        return None, (f"{framework} trains LoRA by switches (attention, MLP, the output layer); "
                      f"{', '.join(t)} names a module none of them covers")
    on = [name for key, name in (("train_attn", "attention"), ("train_mlp", "MLP"), ("train_unembed", "output layer"))
          if sw.get(key)]
    return f"{' and '.join(on)} ({framework}'s nearest switches to {', '.join(t)})", None


def _resumes(framework: str) -> bool:
    ext = external(framework)
    return ext is None or ext.resumes  # OpenTrain's own loops save and resume


def _applies(pair: str, method: str, keys: list[str]) -> bool:
    framework, _, trainer = pair.partition("@") if "@" in pair else (NATIVE.get(pair, "own"), "@", pair)
    cap = capabilities(framework, trainer)
    return bool(cap) and all(k in cap.options.get(method, ()) for k in keys)


