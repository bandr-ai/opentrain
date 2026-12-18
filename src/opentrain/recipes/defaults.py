"""Recipes: tested defaults for training a small model on one narrow task, so nobody guesses.

Four methods (run by ``opentrain.recipes.backends.gpu_train``): ``sft`` on reference answers, ``rejection``
sampling (train on the model's own graded-correct answers), on-policy distillation (``opd``: a
same-family teacher scores the student's own tokens) and ``rl`` (GRPO on the grader's score).

A recipe is picked from three things OpenTrain already knows: the kind of task (read from how the
dataset is graded), how many training rows there are, and the base model's size. It says what to
do before training (distil when answers are missing), the LoRA settings, and what to try next if
the first run does not beat the baseline.

The numbers follow common LoRA practice for instruction-tuned models (rank 16-32 on all linear
layers, a learning rate near 2e-4 for small models and lower for larger ones, more passes over
small datasets and fewer over large ones). They are starting points measured on our own demo
tasks (``docs/RECIPES.md``), not guarantees: the held-out score decides, every time.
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
              "rows; cents, and the bar every training run must beat",
    "sft": "learn the reference answers (cross-entropy on the answer tokens)",
    "rejection": "sample several answers per prompt, keep the ones the grader passes, train on those",
    "opd": "on-policy distillation: a bigger model of the same family scores the student's own answers, token "
           "by token",
    "rl": "GRPO: sample a group per prompt, reward = grader score, push toward the better-than-average answers",
}
PROVEN = {
    "prompt": "GEPA (Agrawal et al., 2025): prompt evolution from graded answers.",
    "sft": "Supervised fine-tuning with LoRA (Hu et al., 2021).",
    "rejection": "STaR (Zelikman et al., 2022); rejection-sampling fine-tuning (Yuan et al., 2023).",
    "opd": "On-policy distillation, GKD (Agarwal et al., 2024).",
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
    "opd": {"steps": 40, "prompts_per_step": 16, "samples": 2, "temperature": 1.0, "max_new_tokens": 512},
    "rl": {"steps": 40, "prompts_per_step": 16, "samples": 8, "temperature": 1.0, "max_new_tokens": 512},
}
"""``steps`` here is only the fallback for a spec that names none; ``recipe`` sizes it to the data
(``sampling_steps``)."""

ADAM = {"beta1": 0.9, "beta2": 0.99, "grad_clip_norm": 1.0}
"""Adam for the sampling methods (rejection, OPD, RL, ``rl_update``): betas 0.9 and 0.99, gradients clipped at
norm 1. The GPU loop, Tinker and River all run it. Fireworks' loop passes only the learning rate, so it runs the
SDK's defaults (fireworks-ai 1.2.39: betas 0.9 and 0.95, no clipping)."""

RL_LEARNING_RATE = 4e-5
"""RL's default learning rate for a model up to 10B (single-turn RL and ``rl_update`` alike); larger models halve
it. The agent can set its own."""


def rl_learning_rate(params_b: float | None) -> float:
    return RL_LEARNING_RATE if (params_b or 0) <= 10 else RL_LEARNING_RATE / 2


def sampling_steps(rows: int, prompts_per_step: int = 16) -> int:
    """About two passes over the training prompts at ``prompts_per_step`` a step, 20 to 100 steps:
    ceil(2 * rows / 16) = rows / 8 by default."""
    return max(20, min(100, -(-2 * rows // max(1, prompts_per_step))))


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


GEN_BY_KIND = {"reason": 512, "answer": 384}
"""``max_new_tokens`` by task kind (else 96), only when no answer length was measured."""


def gen_tokens(kind: str, lengths: list[int] | None = None, source: str | None = None) -> tuple[int, str]:
    """``max_new_tokens`` for the sampling methods, and why: room for the longest answers measured (``lengths``, in
    tokens), with headroom: 1.5x the 95th percentile of the model's own answers (``source`` says whose), 2x of
    reference answers (a model's answers often run longer than its references), rounded up to 32, 64 to 4096.
    With nothing measured, by task kind."""
    lens = sorted(int(x) for x in lengths or [] if isinstance(x, (int, float)) and x > 0)
    if not lens:
        g = GEN_BY_KIND.get(kind, 96)
        return g, f"by task kind ({kind}): no answer lengths measured"
    p95 = lens[min(len(lens) - 1, int(0.95 * len(lens)))]
    head = 2.0 if "reference" in (source or "reference") else 1.5
    g = min(4096, max(64, -(-int(p95 * head) // 32) * 32))
    return g, f"{head:g}x the 95th-percentile length of {source or 'the reference answers'} ({p95} tokens)"


def _params_b(model: str) -> float:
    from opentrain.recipes.models import size_b

    return size_b(model) or 8.0


def recipe(kind: str, rows: int, base_model: str, *, labelled: int | None = None, method: str | None = None,
           grader: dict[str, Any] | None = None, trainer: str | None = None, prompt_model: str | None = None,
           reflection_model: str | None = None, priors: list[dict[str, Any]] | None = None,
           answer_tokens: list[int] | None = None, answers_from: str | None = None) -> dict[str, Any]:
    """The settings for one run, and why. ``method`` defaults to the plan's first step. ``prompt_model`` is
    how the base model is called for inference (``modal/<base>``): with one, the plan starts with ``prompt``.
    ``priors``: past results for this task kind and model size (``ledger.priors``); when one of this method
    gained for certain (its interval above zero) with other settings, the recipe starts from those.
    ``answer_tokens``: measured answer lengths (``answers_from`` says whose) that size ``max_new_tokens``
    (``gen_tokens``); rank and learning rate stay by task kind."""
    p = _params_b(base_model)
    graded_here = (grader or {}).get("type") in GRADED_HERE
    teacher = teacher_for(base_model, trainer)
    plan = _plan(kind, graded_here, teacher, prompt_ok=bool(prompt_model))
    if (method or plan[0]) == "prompt":
        return _prompt_recipe(kind, rows, base_model, plan, prompt_model, reflection_model)
    epochs = 4 if rows < 100 else 3 if rows < 500 else 2 if rows < 5000 else 1
    if kind == "label":
        rank, lr = 16, 2e-4
    elif kind in ("extract", "reason"):
        rank, lr = 32, 2e-4
    else:
        rank, lr = 32, 1e-4
    if p > 10:
        lr /= 2
    method = method or plan[0]
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; one of {', '.join(METHODS)}")
    gen, gen_why = gen_tokens(kind, answer_tokens, answers_from)
    extra: dict[str, Any] = {}
    batch = 8
    if method == "rejection":
        lr, batch = lr / 2, 16
        extra = {**SAMPLING["rejection"], "max_new_tokens": gen}
    elif method == "rl":
        lr, rank = rl_learning_rate(p), min(rank, 32)
        extra = {**SAMPLING["rl"], "steps": sampling_steps(rows, SAMPLING["rl"]["prompts_per_step"]),
                 "max_new_tokens": gen}
    elif method == "opd":
        lr = 1e-4 if p <= 10 else 5e-5
        extra = {**SAMPLING["opd"], "steps": sampling_steps(rows, SAMPLING["opd"]["prompts_per_step"]),
                 "max_new_tokens": gen, "teacher": teacher}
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
    before = []
    if p == 8.0 and _size_unknown(base_model):
        before.append(f"{base_model}'s size is unknown (not in the catalog, not read from Hugging Face, none in its "
                      "name): settings assume 8B; trainer_set reads it from the Hub")
    if labelled is not None and labelled < rows and method in ("sft", "rejection", "rl"):
        before.append(f"distil: {rows - labelled} training rows have no answer; label them with a strong model first "
                      "(dataset_label), then check a few by hand")
    if rows < 30:
        before.append(f"only {rows} training rows: add more (aim for 100+) or expect a small gain")
    if_not = ["more and more varied rows beat more epochs",
              "try a larger base model before tuning settings",
              f"one sweep: learning rate {lr / 2:g} and {lr * 2:g}, keep the best held-out score"]
    nxt = [m for m in plan if m not in (method, "prompt")]
    if "prompt" in plan:
        if_not.insert(0, "the bar is the best prompt version, not the bare base: a run that only beats the base "
                         "is not worth its cost")
    if nxt:
        if_not.insert(0, f"next method: {nxt[0]} ({METHODS[nxt[0]]})")
    if kind == "answer":
        if_not.insert(0, "distil from the best baseline's answers: a strong teacher's outputs are often better "
                         "targets than hand-written ones")
    shown = ", ".join(f"{k} {v}" for k, v in extra.items() if k not in ("grader", "temperature"))
    seen = [r for r in priors or [] if str(r.get("method") or "").split(":")[0] == method]
    starting = {"epochs": "by rows: 4 under 100, 3 under 500, 2 under 5,000, else 1",
                "learning_rate": (f"{RL_LEARNING_RATE:g} for RL, halved above 10B" if method == "rl" else
                                  "by task kind (2e-4 for labels, extraction and reasoning, else 1e-4), halved "
                                  "above 10B" + (", halved again for rejection" if method == "rejection" else "")),
                "lora_rank": "16 for labels, else 32", "batch_size": "8 (16 for rejection)"}
    if method in SAMPLING:
        table = ", ".join(f"{k} {v}" for k, v in SAMPLING[method].items() if k not in ("steps", "max_new_tokens"))
        starting["extra"] = (f"{table} from the {method} table"
                             + ("; steps about two passes over the rows, 20 to 100" if "steps" in extra else "")
                             + f"; max_new_tokens {gen_why}")
    if learned:
        starting["learned"] = learned["said"]
    return {**({"learned": learned["said"]} if learned else
               {"learned": f"{len(seen)} past runs of {method} on similar work; none gained for certain with "
                           "other settings, so these are the defaults"} if seen else {}),"kind": kind, "about": KINDS.get(kind, kind), "method": method, "method_about": METHODS[method],
            "plan": plan, "epochs": epochs, "lora_rank": rank, "learning_rate": lr, "batch_size": batch,
            "extra": extra, "before": before, "if_it_does_not_beat_the_baseline": if_not,
            "starting_points": {**starting, "yours_to_change": STARTING_NOTE},
            "why": f"{kind} task, {rows} rows, {p:g}B base, {method}: rank {rank}, lr {lr:g}"
                   + (f", {epochs} epochs" if method == "sft" else f", {shown}")
                   + (f"; {learned['said']}" if learned else "")}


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
                   reflection_model: str | None) -> dict[str, Any]:
    from opentrain.recipes.prompt_opt import DEFAULTS, estimate

    if not prompt_model:
        raise ValueError(f"prompt needs the base model callable for inference (e.g. modal/{base_model}); pass "
                         "settings.model")
    reflection_model = reflection_model or "anthropic/claude-opus-5-5"
    val = max(3, min(DEFAULTS["val_rows"], rows // 3))
    budget = max(val * 3, min(400, DEFAULTS["budget"] + 2 * val))
    extra = {"model": prompt_model, "reflection_model": reflection_model, "budget": budget,
             "minibatch": DEFAULTS["minibatch"], "val_rows": val}
    starting = {"budget": f"{DEFAULTS['budget']} metric calls plus two per validation row, at least three per "
                          "validation row, at most 400",
                "val_rows": f"a third of the rows, 3 to {DEFAULTS['val_rows']}",
                "minibatch": f"{DEFAULTS['minibatch']} rows per reflection step",
                "reflection_model": "the chat's own model", "yours_to_change": STARTING_NOTE}
    before = [f"only {rows} training rows: GEPA needs at least 6, and a validation split under ~15 rows is noisy"] \
        if rows < 30 else []
    return {"kind": kind, "about": KINDS.get(kind, kind), "method": "prompt", "method_about": METHODS["prompt"],
            "plan": plan, "extra": extra, "before": before, "starting_points": starting,
            "cost_estimate": estimate(budget, extra["minibatch"], prompt_model, reflection_model),
            "if_it_does_not_beat_the_baseline": [
                "hand-write the prompt you would give a careful contractor (prompt_version) and score that",
                f"train: next method {next((m for m in plan if m != 'prompt'), 'sft')}, gated against the best "
                "prompt version"],
            "why": f"{kind} task, {rows} rows: try the base with a better system prompt first ({budget} metric calls "
                   f"on training rows, {val} of them for validation; reflection by {reflection_model})"}


STARTING_NOTE = ("these are rules of thumb, not measured on this data: set any of them (run dataset settings and "
                 "arguments, run ladder settings per rung) when the rows, the model or the goal call for it, and "
                 "say why; `plan` is the order methods are usually worth trying, not one to follow")


def _plan(kind: str, graded_here: bool, teacher: str | None, prompt_ok: bool = False) -> list[str]:
    """Methods worth trying, in order. ``prompt`` first whenever the base model can be called (no training,
    the bar to beat); then SFT wherever there are references (cheapest, most stable); RL and rejection
    sampling only with a grader that runs in the loop; distillation when a same-family teacher exists."""
    plan = _train_plan(kind, graded_here, teacher)
    return ["prompt", *plan] if prompt_ok else plan


def _train_plan(kind: str, graded_here: bool, teacher: str | None) -> list[str]:
    if kind == "reason":
        plan = ["sft", "rl", "rejection"] if graded_here else ["sft"]
    elif kind == "answer":
        # free-form answers: a judge or command grader cannot score samples in the loop, but a python
        # reward can, so then the model also learns from its own scored answers (rejection, then RL)
        plan = ["sft", "rejection", "rl"] if graded_here else ["sft"]
    else:
        plan = ["sft", "rejection"] if graded_here else ["sft"]
    if teacher:
        plan.insert(1 if kind != "answer" else 0, "opd")
    return plan
