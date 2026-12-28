"""Recipes: the settings one run needs, and which of them were defaulted rather than chosen.

Four methods (run by ``opentrain.recipes.backends.gpu_train``): ``sft`` on reference answers, ``rejection``
sampling (train on the model's own graded-correct answers), on-policy distillation (``opd``: a
same-family teacher scores the student's own tokens) and ``rl`` (GRPO on the grader's score).

A run cannot start without a value for each setting, so each method has one plain default (``DEFAULTS``:
the same for every model size and dataset size; common LoRA values, not measured on this data). A recipe
reports every setting it filled from them in ``defaulted``, so the agent sees which values nobody chose. The
methods listed in ``plan`` are the ones this data and model can run (a grader in the loop, a same-family
teacher), not a ranking.
"""

from __future__ import annotations

import re
from typing import Any

KINDS = {
    "label": "short answers from a fixed set (classification, routing, yes/no)",
    "extract": "structured output (JSON, fields, numbers)",
    "reason": "a checkable final answer after working (math, logic): long references, a number/regex/exact check",
    "answer": "free-form answers graded by a judge, a command or a python reward",
}

METHODS = {
    "prompt": "no training: GEPA rewrites the base model's system prompt from its graded answers on training "
              "rows; cents",
    "sft": "learn the reference answers (cross-entropy on the answer tokens)",
    "rejection": "sample several answers per prompt, keep the ones the grader passes, train on those",
    "opd": "on-policy distillation: a bigger model of the same family scores the student's own answers, token "
           "by token",
    "rl": "GRPO: sample a group per prompt, reward = grader score, push toward the better-than-average answers",
}
ALIASES = {"grpo": "rl", "gkd": "opd", "on-policy-distillation": "opd", "on_policy_distillation": "opd",
           "rejection-sampling": "rejection", "rejection_sampling": "rejection", "gepa": "prompt"}
"""Other names for the methods above, the one table every place that reads a method name resolves through."""


def canonical(method: Any) -> Any:
    """The method name ``METHODS`` uses for ``method`` (``grpo`` -> ``rl``); anything else unchanged."""
    if not isinstance(method, str):
        return method
    m = method.strip().lower()
    return ALIASES.get(m, m) if (m in METHODS or m in ALIASES) else method


PROVEN = {
    "prompt": "GEPA (Agrawal et al., 2025): prompt evolution from graded answers.",
    "sft": "Supervised fine-tuning with LoRA (Hu et al., 2021).",
    "rejection": "STaR (Zelikman et al., 2022); rejection-sampling fine-tuning (Yuan et al., 2023).",
    "opd": "On-policy distillation (Agarwal et al., 2024); on fixed answers, Semi-OPD (arXiv 2610.11291, 2026).",
    "rl": "GRPO, from DeepSeekMath (Shao et al., 2024).",
}
"""Where each method is proven, shown with it on the Recipes page."""
GRADED_HERE = ("exact", "contains", "regex", "json", "number", "python")
"""Graders that run inside the training loop (rejection sampling and RL need a score per sample)."""

# The sampling methods' settings: the one place they are written down. ``recipe`` starts from these, and the
# GPU loop (``backends/algorithm.py``, which this file is shipped next to) fills in any the spec leaves out.
# This module imports only the standard library at the top so it can run there as a loose file.
SAMPLING: dict[str, dict] = {
    "rejection": {"rounds": 2, "samples": 8, "keep": 2, "temperature": 1.0, "max_new_tokens": 512},
    "opd": {"steps": 40, "prompts_per_step": 64, "samples": 1, "temperature": 1.0, "max_new_tokens": 512},
    "rl": {"steps": 40, "prompts_per_step": 16, "samples": 8, "temperature": 1.0, "max_new_tokens": 512},
}
"""``steps`` here is only the fallback for a spec that names none; ``recipe`` sets it from the rows
(``sampling_steps``), reported as defaulted; the agent may set any number."""

OPD_LOOP: dict[str, Any] = {"rollouts": "fixed", "advantage_clip": 5.0, "stop_on_collapse": 0.3}
"""On-policy distillation in OpenTrain's own loops (``backends/algorithm.py``), when the recipe does not say.
``rollouts``: fixed (the starting student's answers, scored by the teacher once) or fresh (sampled and scored at every
step). ``advantage_clip``: the most one token's teacher-student log-probability difference counts for (0: no limit).
``stop_on_collapse``: how much the share of cut-off or repeating answers may rise before the run stops (0: never).
Another framework's loop does none of these, so it refuses them (``frameworks.check``)."""

SAMPLER_SHARE = {"opd:fixed": 0.5, "opd:fresh": 0.25}
"""The share of the GPU the vLLM sampler takes. Distillation on fixed answers samples before the teacher loads and
gives the memory back; on fresh ones the sampler, the student and the teacher share the GPU throughout."""


def sampler_share(method: str, rollouts: str | None = None) -> float:
    return SAMPLER_SHARE.get(f"{method}:{rollouts or OPD_LOOP['rollouts']}", 0.3)


ADAM = {"beta1": 0.9, "beta2": 0.99, "grad_clip_norm": 1.0}
"""Adam for the sampling methods (rejection, OPD, RL, ``rl_update``): betas 0.9 and 0.99, gradients clipped at
norm 1. The GPU loop, Tinker and River all run it. Fireworks' loop passes only the learning rate, so it runs the
SDK's defaults (fireworks-ai 1.2.49: betas 0.9 and 0.95, no clipping)."""

RL_LEARNING_RATE = 4e-5
"""RL's default learning rate (single-turn RL and ``rl_update`` alike), for any model size."""

DEFAULTS: dict[str, dict[str, Any]] = {
    "sft": {"epochs": 2, "lora_rank": 32, "learning_rate": 1e-4, "batch_size": 8},
    "rejection": {"epochs": 2, "lora_rank": 32, "learning_rate": 5e-5, "batch_size": 16},
    "rl": {"epochs": 2, "lora_rank": 32, "learning_rate": RL_LEARNING_RATE, "batch_size": 8},
    "opd": {"epochs": 2, "lora_rank": 32, "learning_rate": 1e-4, "batch_size": 8},
}
"""One plain value per setting and method, used only when nothing set it; never sized by the model or the data."""

GEN_TOKENS = 512
"""``max_new_tokens`` for the sampling methods when no answer length was measured."""


STEP_RANGE = (20, 100)
"""The default's bounds when the agent sets no steps (a stated default, shown as defaulted with its price): two
passes would grow without bound with the rows (2,500 steps, 29 hours for 20,000 rows)."""


def sampling_steps(rows: int, prompts_per_step: int = 16) -> int:
    """About two passes over the training prompts at ``prompts_per_step`` a step, kept within ``STEP_RANGE``:
    ceil(2 * rows / 16) = rows / 8 for RL. Only a default: the agent's ``steps`` is used as given."""
    lo, hi = STEP_RANGE
    return max(lo, min(hi, -(-2 * rows // max(1, prompts_per_step))))


# Student -> same-tokenizer teacher for on-policy distillation (a larger model of the same family,
# small enough to share one GPU with the student and its sampler).
TEACHERS = [
    (r"^Qwen/Qwen3\.5-(0\.8|2|4)B", "Qwen/Qwen3.5-9B"),
    (r"^Qwen/Qwen3-(0\.6|1\.7|4)B", "Qwen/Qwen3-8B"),
    (r"^Qwen/Qwen3-8B$", "Qwen/Qwen3-14B"),  # 8B + 14B fit one H200
    (r"^Qwen/Qwen2\.5-(0\.5|1\.5|3)B-Instruct", "Qwen/Qwen2.5-7B-Instruct"),
    (r"^meta-llama/Llama-3\.2-(1|3)B-Instruct", "meta-llama/Llama-3.1-8B-Instruct"),
    (r"^google/gemma-3-(270m|1b)-it", "google/gemma-3-4b-it"),
]


# The same on Tinker, where the teacher is hosted and need not share the student's GPU: the family's
# largest model there. The tokenizer probe still checks each pair before anything is sampled.
TINKER_TEACHERS = [
    (r"^Qwen/Qwen3\.5-(4|9)B", "Qwen/Qwen3.5-397B-A17B"),
    (r"^Qwen/Qwen3\.6-35B-A3B", "Qwen/Qwen3.5-397B-A17B"),
    (r"^thinkingmachines/Inkling-2-Mini", "thinkingmachines/Inkling-2-Small"),
    (r"^thinkingmachines/Inkling-Small", "thinkingmachines/Inkling"),
]


# On River, the hosted teachers River lists for the same family (River's own Qwen3.5 checkpoints are FP8).
RIVER_TEACHERS = [
    (r"^Qwen/Qwen3\.5-9B$", "Qwen/Qwen3.5-397B-A17B-FP8"),
    (r"^Qwen/Qwen3\.5-122B-A10B-FP8$", "Qwen/Qwen3.5-397B-A17B-FP8"),
]


def teacher_for(base_model: str, trainer: str | None = None) -> str | None:
    table = {"tinker": TINKER_TEACHERS, "river": RIVER_TEACHERS}.get(trainer or "", TEACHERS)
    return next((t for pat, t in table if re.match(pat, base_model)), None)


def task_kind(grader: dict[str, Any] | None, references: list[str] | None = None) -> str:
    g = (grader or {}).get("type")
    refs = [r for r in (references or []) if r]
    median = sorted(len(r) for r in refs)[len(refs) // 2] if refs else 0
    # Working before a checked final answer: a number/regex check on long references (GSM8K-like),
    # or an exact/contains check on very long ones.
    if (g in ("number", "regex") and median > 40) or (g in ("exact", "contains") and median > 120):
        return "reason"
    if g in ("json", "number", "regex"):
        return "extract"
    if g in ("exact", "contains"):
        if refs and len(set(refs)) <= max(12, len(refs) // 5) and max(len(r) for r in refs) <= 40:
            return "label"
        return "extract"
    return "answer"


def gen_tokens(kind: str, lengths: list[int] | None = None, source: str | None = None) -> tuple[int, str]:
    """``max_new_tokens`` for the sampling methods, and why: room for the longest answers measured (``lengths``, in
    tokens), with headroom: 1.5x the 95th percentile of the model's own answers (``source`` says whose), 2x of
    reference answers (a model's answers often run longer than its references), rounded up to 32, 64 to 4096.
    With nothing measured, ``GEN_TOKENS``."""
    lens = sorted(int(x) for x in lengths or [] if isinstance(x, (int, float)) and x > 0)
    if not lens:
        return GEN_TOKENS, f"defaulted to {GEN_TOKENS}: no answer lengths measured"
    p95 = lens[min(len(lens) - 1, int(0.95 * len(lens)))]
    head = 2.0 if "reference" in (source or "reference") else 1.5
    g = min(4096, max(64, -(-int(p95 * head) // 32) * 32))
    return g, f"{head:g}x the 95th-percentile length of {source or 'the reference answers'} ({p95} tokens)"


def recipe(kind: str, rows: int, base_model: str, *, labelled: int | None = None, method: str | None = None,
           grader: dict[str, Any] | None = None, trainer: str | None = None, prompt_model: str | None = None,
           reflection_model: str | None = None, priors: list[dict[str, Any]] | None = None,
           answer_tokens: list[int] | None = None, answers_from: str | None = None) -> dict[str, Any]:
    """The settings for one run. ``method`` defaults to the first method in ``plan`` (and says so in
    ``defaulted``). ``prompt_model`` is how the base model is called for inference (``modal/<base>``): with
    one, ``prompt`` can run. ``priors``: past results for this task kind and model size (``ledger.priors``);
    when one of this method gained for certain (its interval above zero) with other settings, the recipe starts
    from those and says so (``learned``). ``answer_tokens``: measured answer lengths (``answers_from`` says
    whose) that size ``max_new_tokens`` (``gen_tokens``). ``defaulted``: each setting filled from ``DEFAULTS``
    (nobody chose it), with its value."""
    method = canonical(method)
    graded_here = (grader or {}).get("type") in GRADED_HERE
    teacher = teacher_for(base_model, trainer)
    plan = _plan(graded_here, teacher, prompt_ok=bool(prompt_model))
    defaulted: dict[str, Any] = {} if method else {"method": plan[0]}
    if (method or plan[0]) == "prompt":
        return _prompt_recipe(kind, rows, base_model, plan, prompt_model, reflection_model, defaulted)
    method = method or plan[0]
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; one of {', '.join(METHODS)}")
    d = DEFAULTS[method]
    epochs, rank, lr, batch = d["epochs"], d["lora_rank"], d["learning_rate"], d["batch_size"]
    gen, gen_why = gen_tokens(kind, answer_tokens, answers_from)
    extra: dict[str, Any] = {}
    if method in SAMPLING:
        extra = {**SAMPLING[method], "max_new_tokens": gen}
        if method != "rejection":
            extra["steps"] = sampling_steps(rows, SAMPLING[method]["prompts_per_step"])
        if method == "opd":
            extra["teacher"] = teacher
    if method in ("rejection", "rl"):
        if not graded_here:
            raise ValueError(f"{method} needs a grader that runs in the training loop ({', '.join(GRADED_HERE)}); "
                             f"this dataset's is {(grader or {}).get('type') or 'not set'}. Use sft or opd.")
        extra["grader"] = grader
    if method == "opd" and not teacher:
        raise ValueError(f"no same-family teacher known for {base_model}; pass extra.teacher, or use sft")
    learned = _learned(priors or [], method, {"learning_rate": lr, "lora_rank": rank, "epochs": epochs,
                                               "steps": extra.get("steps")})
    if learned:
        lr, rank, epochs = (learned["use"].get(k, v) for k, v in (("learning_rate", lr), ("lora_rank", rank),
                                                                  ("epochs", epochs)))
        if "steps" in learned["use"]:
            extra["steps"] = learned["use"]["steps"]
    used = learned["use"] if learned else {}
    defaulted.update({k: v for k, v in (("lora_rank", rank), ("learning_rate", lr), ("batch_size", batch))
                      if k not in used})
    if method == "sft" and "epochs" not in used:
        defaulted["epochs"] = epochs
    if method == "opd":  # the loop's own defaults: said here, not written into the settings another loop would refuse
        defaulted.update(OPD_LOOP)
    defaulted.update({k: v for k, v in extra.items() if k not in ("grader", "teacher") and k not in used
                      and not (k == "max_new_tokens" and answer_tokens)})
    before = []
    if _size_unknown(base_model):
        before.append(f"{base_model}'s size is unknown (not in the catalog, not read from Hugging Face, none in its "
                      "name): memory and price estimates assume 8B; trainer_set reads it from the Hub")
    if labelled is not None and labelled < rows and method in ("sft", "rejection", "rl"):
        before.append(f"{rows - labelled} training rows have no answer")
    seen = [r for r in priors or [] if str(r.get("method") or "").split(":")[0] == method]
    return {**({"learned": learned["said"]} if learned else
               {"learned": f"{len(seen)} past runs of {method} on similar work; none gained for certain with "
                           "other settings"} if seen else {}),
            "kind": kind, "about": KINDS.get(kind, kind), "method": method, "method_about": METHODS[method],
            "plan": plan, "epochs": epochs, "lora_rank": rank, "learning_rate": lr, "batch_size": batch,
            "extra": extra, "before": before, "defaulted": defaulted,
            "max_new_tokens_from": gen_why if method in SAMPLING else None,
            "why": f"{method} on {rows} rows: rank {rank}, lr {lr:g}"
                   + (f", {epochs} epochs" if method == "sft" else "")
                   + (f"; {learned['said']}" if learned else "")
                   + (f"; defaulted, not chosen: {', '.join(k for k in defaulted)}" if defaulted else "")}


def _size_unknown(base_model: str) -> bool:
    from opentrain.recipes.models import size_b

    return size_b(base_model) is None


def _learned(priors: list[dict[str, Any]], method: str, defaults: dict[str, Any]) -> dict[str, Any] | None:
    """The settings to start from when past runs of ``method`` say so: the run with the highest certain gain (its
    interval above zero, decided on held-out rows), if it trained with other settings than ``defaults``.
    ``{"use": {...}, "said": text}``. A ladder's dev-slice rows and undecided comparisons never teach another
    project anything: a noisy result on a few rows would carry its luck to every project after it."""
    runs = [r for r in priors if str(r.get("method") or "").split(":")[0] == method and r.get("recipe")
            and r.get("split") != "dev" and r.get("decided") is not False]
    sure = [r for r in runs if (r.get("ci") or [0, 0])[0] > 0 and r.get("better", True)]
    if not sure:
        return None
    best = max(sure, key=lambda r: r["ci"][0])
    keys = ("learning_rate", "lora_rank", "epochs") if method == "sft" else ("learning_rate", "lora_rank", "steps")
    use = {k: best["recipe"][k] for k in keys if best["recipe"].get(k) is not None and best["recipe"][k] != defaults.get(k)}
    if not use:
        return None
    gained = sum(1 for r in runs if (r.get("ci") or [0, 0])[0] > 0)
    where = best.get("dataset") or best.get("goal") or "another project"
    cost = f", ${best['cost_usd']:.2f}" if isinstance(best.get("cost_usd"), (int, float)) else ""
    said = (f"based on {len(runs)} past runs ({gained} with a certain gain): "
            + ", ".join(f"{k.replace('_', ' ')} {v:g}" if isinstance(v, float) else f"{k.replace('_', ' ')} {v}"
                        for k, v in use.items())
            + f" instead of the default, from {best.get('base_model')} on {where} (+{best['delta']:.3f}, "
              f"{round(100 * best.get('level', 0.95)):g}% interval {best['ci'][0]:.3f} to {best['ci'][1]:.3f}{cost})")
    return {"use": use, "said": said}


def _prompt_recipe(kind: str, rows: int, base_model: str, plan: list[str], prompt_model: str | None,
                   reflection_model: str | None, defaulted: dict[str, Any]) -> dict[str, Any]:
    from opentrain.recipes.prompt_opt import DEFAULTS as GEPA
    from opentrain.recipes.prompt_opt import estimate

    if not prompt_model:
        raise ValueError(f"prompt needs the base model callable for inference (e.g. modal/{base_model}); pass "
                         "settings.model")
    if not reflection_model:
        reflection_model = "anthropic/claude-opus-5-6"
        defaulted = {**defaulted, "reflection_model": reflection_model}
    val = max(3, min(GEPA["val_rows"], rows // 3))
    budget = max(val * 3, min(400, GEPA["budget"] + 2 * val))
    extra = {"model": prompt_model, "reflection_model": reflection_model, "budget": budget,
             "minibatch": GEPA["minibatch"], "val_rows": val}
    defaulted = {**defaulted, "budget": budget, "minibatch": GEPA["minibatch"], "val_rows": val}
    before = [f"{rows} training rows: GEPA needs at least 6"] if rows < 6 else []
    return {"kind": kind, "about": KINDS.get(kind, kind), "method": "prompt", "method_about": METHODS["prompt"],
            "plan": plan, "extra": extra, "before": before, "defaulted": defaulted,
            "cost_estimate": estimate(budget, extra["minibatch"], prompt_model, reflection_model),
            "why": f"prompt: {budget} metric calls on training rows, {val} of them for validation; reflection by "
                   f"{reflection_model}; defaulted, not chosen: {', '.join(defaulted)}"}


def _plan(graded_here: bool, teacher: str | None, prompt_ok: bool = False) -> list[str]:
    """The methods this data and model can run, not a ranking: ``prompt`` when the base model can be called,
    ``sft`` (references), ``opd`` with a same-family teacher, ``rejection`` and ``rl`` with a grader that runs in
    the loop."""
    return [*(["prompt"] if prompt_ok else []), "sft", *(["opd"] if teacher else []),
            *(["rejection", "rl"] if graded_here else [])]
