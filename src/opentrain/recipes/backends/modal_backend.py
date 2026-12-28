"""Modal: train on a Modal GPU, and serve base models and trained versions from Modal.

Modal is compute, not a fine-tuning API: OpenTrain ships its own trainer (TRL + PEFT LoRA, in
``opentrain_modal.py``) and runs it there. One code path, any GPU Modal offers, billed per second
on your own Modal account. Credentials are Modal's own (``~/.modal.toml`` from ``modal setup``, or
``MODAL_TOKEN_ID`` / ``MODAL_TOKEN_SECRET``).

Training. ``launch`` spawns a detached worker (``python -m opentrain.recipes.backends.modal_backend
<job.json>``) like the local and Tinker backends. The worker runs the Modal app ephemerally and
streams the trainer's steps (loss, progress) into the job file. Cancelling stops the app, which
stops the GPU. The adapter lands on the ``opentrain`` Modal volume; the checkpoint is
``modal://<job_id>``.

Serving. ``endpoint(base, adapter)`` returns an OpenAI-compatible endpoint: one deployed app per
base model (vLLM, scale to zero), serving the base as ``base`` and every adapter trained on it under
its job id. Adding an adapter redeploys that app (rolling, no downtime). Requests carry a key
OpenTrain generated and keeps in the auth store (``OPENTRAIN_MODAL_KEY``). The first request after
idle waits for a cold start (a few minutes the first time the image builds, then about a minute).

Cost. Training is billed GPU seconds at Modal's list price (https://modal.com/pricing, read
2026-11-26), measured from the container's start to the adapter save. Serving is attributed per
answer as its latency times the GPU's price divided by the answers in flight at once, so a
batch of eight concurrent answers splits the GPU between them. Cold starts and idle time before
scale-down are not attributed to any answer; Modal's bill is the truth.
"""

from __future__ import annotations

import base64
import importlib.util
import json
import os
import re
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from opentrain import jsonl
from opentrain.kernel.plugs import Endpoint, JobStatus, TrainSpec
from opentrain.recipes.backends import (
    JobStore,
    answering_on,
    check,
    missing_modules,
    serving_key_for,
    spec_from_dict,
    spec_to_dict,
    worker_main,
)
from opentrain.recipes.frameworks import FALLBACK_KEY, chosen_by_default, external, framework_of, named, resolved
from opentrain.recipes.models import RUNTIME_MAX_RANK, SERVE_VLLM, serve_command, spec_template_kwargs

APP_FILE = Path(__file__).with_name("opentrain_modal.py")
KEY_ENV = "OPENTRAIN_MODAL_KEY"
KEY_ID = "modal-serve"

# $/second, modal.com/pricing (read 2026-11-26)
RATES = {"T4": 0.000164, "L4": 0.000222, "A10": 0.000306, "L40S": 0.000542, "A100-40GB": 0.000583,
         "A100-80GB": 0.000694, "H100": 0.001097, "H200": 0.001261, "B200": 0.001736}
CPU_CORES, MEMORY_GIB = 2, 16
"""What every function in ``opentrain_modal`` asks for next to its GPU (``CPU``, ``MEMORY`` there)."""
CPU_RATE = 0.0000131 * CPU_CORES + 0.00000222 * MEMORY_GIB  # $/s for those cores and GiB, modal.com/pricing


BUILD_CORES, BUILD_GIB = 16, 32  # ``kernels_ready``'s CPU container (opentrain_modal.BUILD_CPU, BUILD_MEMORY)
BUILD_RATE = 0.0000131 * BUILD_CORES + 0.00000222 * BUILD_GIB
AVERAGE_RATE = 0.0000131 * 4 + 0.00000222 * 16  # ``average_adapters``' CPU container


class ModalError(RuntimeError):
    pass


def params_b(model: str) -> float | None:
    """Billions of parameters (all of them: what has to fit in memory), see ``models.size_b``."""
    from opentrain.recipes.models import size_b

    return size_b(model)


TRAIN_GPUS = ("L4", "A10", "L40S", "A100-40GB", "A100-80GB", "H100", "H200", "B200")
"""Every GPU Modal sells that OpenTrain's own loop can train on (bf16), cheapest per hour first; ``quote`` lists the
ones that hold a run in ``hardware.options``' order."""


def train_gpu(model: str, max_tokens: int | None = None) -> list[str]:
    """The GPUs an SFT run of ``model`` fits on (``loop_gpu``)."""
    return loop_gpu(model, "sft", None, max_tokens)


def loop_gpu(model: str, method: str, teacher: str | None = None, max_tokens: int | None = None,
             seq_tokens: int | None = None, framework: str = "own", measured: dict[str, Any] | None = None,
             rollouts: str | None = None) -> list[str]:
    """The GPUs one run of ``framework``'s loop fits on (``hardware.train_memory``: the policy, for the sampling
    methods a vLLM sampler in its share of the GPU, and for distillation the teacher; ``measured``: what a run of
    it measured in this project), highest published peak first. ``quote`` prices each for this run and lists them in
    ``hardware.options``' order; the person's ``gpu`` replaces it. When the estimate says none holds it, the biggest
    GPU (``fit_warning`` says why): the estimate is a rule of thumb, so it warns and never refuses."""
    return fit(model, method, teacher, max_tokens, seq_tokens, framework, measured, rollouts)[0]


def fit(model: str, method: str, teacher: str | None = None, max_tokens: int | None = None,
        seq_tokens: int | None = None, framework: str = "own", measured: dict[str, Any] | None = None,
        rollouts: str | None = None) -> tuple[list[str], str | None]:
    """``loop_gpu``'s GPUs, and a warning when the memory estimate says no single GPU holds the run."""
    from opentrain.recipes import hardware

    need = hardware.train_memory(model, method, teacher if method == "opd" else None, max_tokens, seq_tokens,
                                 framework=framework, measured=measured, rollouts=rollouts)
    fits = [g for g in TRAIN_GPUS if hardware.train_fits(g, need)]
    if fits:
        return hardware.by_peak(fits), None  # nothing chosen and nothing measured: highest published peak first
    gb = round(hardware.needed_gb(need))
    what = f"{model} ({method}{', teacher ' + teacher if teacher else ''})"
    size = f" for {max_tokens or 16384}-token examples" if method == "sft" else ""
    return [TRAIN_GPUS[-1]], (f"{what}: the memory estimate (~{gb} GB{size}, a rule of thumb) is more than one GPU "
                             f"holds, so it runs on the biggest ({TRAIN_GPUS[-1]}) and may run out of memory. A "
                             "smoke run measures it; a multi-GPU framework (`recipe framework`: SFT, RL or OPD), a "
                             "trainer that hosts it, or a smaller model or teacher avoids the risk")


def fit_warning(model: str, method: str, teacher: str | None = None, max_tokens: int | None = None,
                seq_tokens: int | None = None, framework: str = "own", measured: dict[str, Any] | None = None,
                rollouts: str | None = None) -> str | None:
    return fit(model, method, teacher, max_tokens, seq_tokens, framework, measured, rollouts)[1]


def ranked(spec: TrainSpec) -> bool:
    """Nobody chose the GPU, and the loop runs on one: the GPUs that hold the run go in order of time to finish
    (cheapest within the person's time), whichever framework trains."""
    if spec.extra.get("gpu") or spec.extra.get("gpus"):
        return False
    fw = external(framework_of(spec, "modal"))
    return fw is None or fw.gpus_per_job == 1


SETUP_S = {"sft": 180, "loop": 360}
"""Seconds before the first step, on top of the GPU's start-up (``hardware.STARTUP_MIN``): the model and
tokenizer loading, and for the sampling methods vLLM starting next to the policy."""
PAD = 1.1
"""The estimate counted while the job runs is the run's time plus 10%; the job reports the real cost when
it ends. Only accounting: the run is never stopped at it."""


def breakdown(spec: TrainSpec, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Where the run's GPU time goes, on an L40S, start-up aside (``hardware.options`` scales it to each GPU, as an
    estimate): steps, tokens sampled and trained,
    and seconds for each. Throughputs are rules of thumb for LoRA on one L40S-class GPU: training ~8k tokens/s
    for a 1B model, scaled by size; sampling ~1.5k tokens/s with vLLM in eager mode with a LoRA (measured on RL
    runs), which batches the group's answers, so it slows only with the square root of size past 4B. A smoke
    run's measured speed replaces all of it (``quote``)."""
    from opentrain.recipes.backends.gpu_train import settings

    p = max(params_b(spec.base_model) or 8, 0.5)
    train_tps, sample_tps = 8000 / p, 1500 / max(1.0, p / 4) ** 0.5
    n_rows = max(1, len(rows))
    prompt = sum(len(json.dumps(r.get("messages", [])[:-1])) / 4 for r in rows) / n_rows
    out: dict[str, Any] = {"model_b": p, "train_tokens_per_s": round(train_tps), "sampled_tokens": 0,
                           "sample_s": 0.0, "teacher_s": 0.0}
    if spec.method == "sft":
        tokens, examples, too_long = sft_tokens(rows, spec.max_tokens)
        trained = tokens * spec.epochs
        return {**out, "setup_s": SETUP_S["sft"], "examples": examples,
                **({"turns_too_long": too_long} if too_long else {}),
                "steps": max(1, -(-examples * spec.epochs // max(1, spec.batch_size))),
                "trained_tokens": round(trained), "train_s": trained / train_tps}
    s = settings({"method": spec.method, "extra": spec.extra})
    gen = int(s["max_new_tokens"]) * 0.6  # most answers stop before the cap
    out.update(setup_s=SETUP_S["loop"], sample_tokens_per_s=round(sample_tps))
    if spec.method == "rejection":
        rounds, keep = int(s["rounds"]), min(int(s["samples"]), int(s["keep"]))
        n = len(rows) * int(s["samples"]) * rounds
        trained = len(rows) * keep * rounds * (prompt + gen)
        steps = rounds * -(-len(rows) * keep // max(1, spec.batch_size))
    else:
        steps = int(s["steps"])
        n = steps * int(s["prompts_per_step"]) * int(s["samples"])
        # one optimizer step over each batch (no reference pass); distillation adds a no-grad student pass
        trained = n * (prompt + gen) * (4 / 3 if spec.method == "opd" else 1)
    answers = n
    if spec.method == "opd" and framework_of(spec, "modal") == "own" and s.get("rollouts") == "fixed":
        from opentrain.recipes.backends.algorithm import CHECK_ANSWERS, check_every

        checks = (steps - 1) // check_every(steps) + 1  # health checks along the way, and after the last step
        n = (0 if spec.extra.get("rollouts_from") else n) + checks * CHECK_ANSWERS
    out.update(steps=steps, answers_sampled=n, sampled_tokens=round(n * gen), sample_s=n * gen / sample_tps,
               trained_tokens=round(trained), train_s=trained / train_tps)
    if spec.method == "opd" and not spec.extra.get("rollouts_from"):  # its answers are scored already
        t = max(params_b(s.get("teacher") or "") or 8, 0.5)
        out.update(setup_s=out["setup_s"] + 120, teacher_s=answers * (prompt + gen) / (24000 / t))
    return out


def _before_steps(spec: TrainSpec, b: dict[str, Any], smoke: dict[str, Any]) -> float:
    """Seconds a run on fixed answers spends sampling and scoring them, which no step's pace includes: what the smoke
    run measured per answer, for this run's answers."""
    did = (smoke.get("match") or {}).get("prepare") or {}
    if not did.get("answers"):
        return 0.0
    sample, score = (float(did.get(k) or 0) / did["answers"] for k in ("sample_s", "score_s"))
    s_answers = b.get("answers_sampled") or 0  # with the health checks' own, which nothing scores
    return s_answers * sample + (0 if spec.extra.get("rollouts_from") else s_answers) * score


def whole(row: dict[str, Any]) -> bool:
    """A row trained as a whole conversation (``gpu_train.trace_tokens``): an agent trace, a session, a mask."""
    return "advantage" in row or is_trace(row) or (row.get("meta") or {}).get("kind") == "session" or any(
        m.get("train", True) is False for m in row.get("messages") or [])


def sft_tokens(rows: list[dict[str, Any]], max_tokens: int) -> tuple[int, int, int]:
    """(tokens, examples, turns left out) SFT trains on, at about 4 characters a token: a conversation longer than
    ``max_tokens`` counts as the windows the GPU splits it into (``windows.split_windows``), each with its context,
    and a turn too long for any window as left out, as it will be."""
    from opentrain.recipes.data.windows import split_windows

    def approx(r: dict[str, Any]) -> int:
        return len(json.dumps(r.get("messages") or [])) // 4

    tokens = examples = 0
    skipped: list[dict[str, Any]] = []
    for r in rows:
        if whole(r):
            ws = split_windows(r, max_tokens, approx, skipped)
            tokens, examples = tokens + sum(approx(w) for w in ws), examples + len(ws)
        else:
            tokens, examples = tokens + approx(r), examples + 1
    return tokens, examples, len(skipped)


def gpu_seconds(spec: TrainSpec, rows: list[dict[str, Any]]) -> float:
    """A rough duration on an L40S, model loading included (``breakdown``)."""
    b = breakdown(spec, rows)
    return b["setup_s"] + b["sample_s"] + b["train_s"] + b["teacher_s"]


def quote(spec: TrainSpec, smoke: dict[str, Any] | None = None, rows: list[dict[str, Any]] | None = None, *,
          gpus: list[str] | None = None, price: Any = None, extra_setup_s: float = 0.0,
          jobs: list[dict[str, Any]] | None = None, trainer: str = "modal") -> dict[str, Any]:
    """What the run should cost, and why: the time breakdown, and minutes and dollars on each GPU that holds it
    (``hardware.options``: measured on a GPU when this run's pace was measured there, else estimated, and each row
    says which), in ``hardware.options``' order (by published peak, or by measured $ x minutes once two GPUs are
    measured). With
    no GPU chosen (``gpu=``, ``train gpu``), the run starts on the first, Modal falling back down the list when it is
    busy; the hold is the first GPU's price for
    its own time, plus ``PAD``. A passed smoke run of the same settings (``smoke``: ``seconds_per_step``, ``gpu``)
    is a measurement on its GPU; earlier runs of this model (``measured.best``) are one on each GPU they ran on.
    ``gpus``, ``price`` ($/s of a GPU) and ``extra_setup_s``: another trainer's list, prices and start-up (RunPod's),
    else Modal's.

    A job that names no framework runs on the default one where it runs the job as asked (``frameworks.resolved``),
    said in ``framework``; ``jobs``: this project's job records, whose measured memory sizes the GPUs
    (``hardware.measured_need``) and whose earlier fallbacks keep a model on the own loop."""
    from opentrain.recipes import hardware

    rows = _rows(spec.data) if rows is None else rows
    if spec.method != "sft" and not external(framework_of(spec, "modal")) and any(
            is_trace(r) or r.get("tools") or any(m.get("tool_calls") for m in r.get("messages") or []) for r in rows):
        raise ValueError(f"{spec.method} samples single-turn answers; this training set has agent traces or tool "
                         "calls, which train with sft (or rebuild the set from single-turn rows)")
    spec, fw = resolved(spec, trainer, rows, jobs)  # ``trainer``: whose frameworks it may default to (RunPod's)
    fw_name = framework_of(spec, trainer)
    measured_mem = hardware.measured_need(jobs, spec.base_model, spec.method, fw_name, spec.max_tokens)
    b = breakdown(spec, rows)
    weighted = spec.method == "sft" and any("advantage" in row for row in rows)
    if weighted:
        b["steps"] = 1
        smoke = None  # a supervised smoke run measures a different update
    gpus = gpus or job_gpus(spec, jobs)
    price = price or rate
    b["setup_s"] = b["setup_s"] + extra_setup_s
    picked = bool(spec.extra.get("gpu"))  # the person's or agent's own gpu=
    chosen = bool(picked or not ranked(spec))  # its list is kept as given (a multi-GPU framework's own)
    run_s = b["sample_s"] + b["train_s"] + b["teacher_s"]
    sps = (smoke or {}).get("seconds_per_step")
    ref, seen, before = None, {}, None
    if sps:
        ref = hardware.gpu_key(smoke.get("gpu")) or smoke.get("gpu")
        run_s = sps * b["steps"] + _before_steps(spec, b, smoke)
        if ref:
            seen[ref] = (run_s, f"measured: smoke run {sps} s/step on {ref}"
                         + (", and its sampling and scoring per answer" if run_s > sps * b["steps"] else ""))
    if spec.method == "sft" and b.get("trained_tokens"):
        # earlier runs of this model on this machine measured their real pace: each GPU they ran on is measured
        # too (a smoke run's GPU keeps the smoke run's own pace)
        from opentrain.recipes import measured

        per_row = b["trained_tokens"] / max(1, spec.epochs) / max(1, b.get("examples") or 1)
        for g in gpus:
            if (hardware.gpu_key(g) or g) in seen:
                continue
            r = measured.best(spec.base_model, "sft", per_row, [g])
            if r and r.get("gpu") == (hardware.gpu_key(g) or g) and r.get("match") != "other length":
                seen[g] = (b["trained_tokens"] / r["tokens_per_s"],
                           f"measured {r['tokens_per_s']:,} tokens/s: {r['evidence']}")
                before = before or r
        if sps:
            pass  # the smoke run's pace is the estimate the other GPUs are scaled from
        elif before is None and (r := measured.best(spec.base_model, "sft", per_row, gpus)):
            before, ref = r, r.get("gpu")  # another GPU or length band: scaled, so still an estimate
            run_s = b["trained_tokens"] / r["tokens_per_s"]
        elif before is not None:
            ref = before.get("gpu")
            run_s = b["trained_tokens"] / before["tokens_per_s"]
    opts = hardware.options(gpus, run_s, rate=price, ref=ref, measured=seen, setup_s=b["setup_s"],
                            basis=((f"smoke run on {ref}" if ref else "a smoke run on a GPU it did not record, taken as an "
                                    "L40S") if sps else
                                   f"earlier runs on {ref} ({before['evidence']})" if before else None))
    if not chosen:
        gpus = [o["gpu"] for o in opts]  # hardware.options' order: by peak, or by measured $ x minutes
    first = next(o for o in opts if o["gpu"] == gpus[0])
    usd = round(first["usd"] * PAD, 4)
    work = (f"{b['steps']} steps at {sps} s/step, measured by the smoke run" if sps else
            _work_line(spec, b) + (f" at {before['tokens_per_s']:,} tokens/s measured on {before['gpu']} "
                                   f"({before['evidence']})" if before else ""))
    method = "Agent RL" if weighted else spec.method
    if weighted:
        work = f"{len(rows)} trajectories, one reward-weighted update"
    assumed = hardware.train_memory(spec.base_model, spec.method, spec.extra.get("teacher"))["assumed"]
    note = (f"{method} on {spec.base_model}: {work}. Starts on {first['gpu']} ("
            + ("the GPU chosen" if picked else "the framework's own GPU list; pass gpu= to choose another" if chosen
               else ("no GPU chosen: the smallest measured $ x minutes" if sum(o["measured"] for o in opts) >= 2
               else "no GPU chosen, fewer than two measured: the highest published peak") + " of the GPUs that hold "
               "it; pass gpu= to choose another") + "), "
            + (f"~{first['minutes_low']:.0f}-{first['minutes']:.0f} min ${first['usd_low']:.2f}-{first['usd']:.2f} "
               "(not measured there: from no speed-up to the published-peak ratio), "
               if first["usd_low"] != first["usd"] else "")
            + f"holds ${usd:.2f} (the safe end +{round((PAD - 1) * 100)}%). "
            f"Per GPU, with a {hardware.STARTUP_MIN}-min start-up guess (the same for every GPU): {hardware.table(opts)}"
            + (f"; measured trade-offs against {first['gpu']}: {t}" if (t := hardware.tradeoffs(opts)) else "")
            + (f"; measured on {before.get('gpu')}: {before['utilization']:.0%} of its peak compute used"
               if before and isinstance(before.get("utilization"), (int, float)) else "")
            + (f"; {', '.join(assumed)}" if assumed else "") + ".")
    tight = fit_warning(spec.base_model, spec.method, spec.extra.get("teacher"), spec.max_tokens, _seq_tokens(spec),
                        fw_name, measured_mem, spec.extra.get("rollouts")) if ranked(spec) else None
    need = hardware.train_memory(spec.base_model, spec.method, spec.extra.get("teacher"), spec.max_tokens,
                                 _seq_tokens(spec), framework=fw_name, measured=measured_mem,
                                 rollouts=spec.extra.get("rollouts"))
    loop = (f"trains with {fw_name}" + (" (default; OpenTrain's own loop if it fails before its first step)"
                                        if fw["default"] and fw_name != "own" else "")
            if fw_name != "own" else "trains with OpenTrain's own loop"
            + (f" ({fw['why']})" if fw["default"] and fw.get("why", "").startswith("own loop:") else ""))
    note += (f" {loop[0].upper() + loop[1:]}; memory ~{hardware.needed_gb(need):.0f} GB "
             f"({need['basis']}).")
    if tight:
        note += f" Warning: {tight}."
    return {"usd": usd, "gpus": gpus, "minutes": first["minutes"], "steps": b["steps"], "gpu_chosen": picked,
            "framework": {**fw, "name": fw_name, "said": loop},
            "memory": {"trainer_gb": round(need["trainer_gb"], 1), "sampler_gb": round(need["sampler_gb"], 1),
                       "basis": need["basis"]},
            **({"warning": tight} if tight else {}),
            "usd_low": first["usd_low"], "minutes_low": first["minutes_low"],
            **({"assumed": assumed} if assumed else {}),
            "basis": first["basis"],
            **({"measured_from": {k: before.get(k) for k in ("match", "gpu", "band", "runs", "evidence")}}
               if before and not sps else {}),
            "breakdown": {k: round(v) if isinstance(v, float) else v for k, v in b.items()}, "options": opts,
            "note": note}


def _work_line(spec: TrainSpec, b: dict[str, Any]) -> str:
    train = f"~{b['trained_tokens'] / 1e6:.2f}M tokens trained (~{b['train_s'] / 60:.0f} min)"
    if spec.method == "sft":
        left = (f"; {b['turns_too_long']} turns too long for any {spec.max_tokens}-token window are left out"
                if b.get("turns_too_long") else "")
        return f"{b['examples']} examples (long sessions split into windows), {b['steps']} steps, {train}{left}"
    s = spec.extra
    shape = (f"{b['steps']} steps x {s.get('prompts_per_step', 16)} prompts x {s.get('samples', 8)} samples"
             if spec.method in ("rl", "opd") else f"{b['steps']} training steps")
    out = (f"{shape} = {b['answers_sampled']} answers, ~{b['sampled_tokens'] / 1e6:.2f}M tokens sampled "
           f"(~{b['sample_s'] / 60:.0f} min), {train}")
    return out + (f", teacher ~{b['teacher_s'] / 60:.0f} min" if b["teacher_s"] else "")


SERVE_GPUS = ("L4", "A10", "L40S", "A100-40GB", "A100-80GB", "H100", "H200", "B200")
"""Every GPU Modal sells that vLLM serves bf16 on."""


def serve_fit(model: str, max_len: int | None = None) -> dict[str, Any]:
    """Where ``model`` serves (``hardware.serve_memory``: its weights as served, the KV cache for its context, CUDA's
    share): every GPU that holds it, highest published peak compute first (each with its $/h); past one GPU, the fewest GPUs of a kind that hold
    it together (``H200:2``: vLLM's tensor parallelism splits the weights and the cache). ``note`` says what it
    needs, each GPU's $/h, and what was assumed (a size nothing gives is taken as 8B). ``ModalError`` past 8 GPUs."""
    from opentrain.kernel import settings
    from opentrain.recipes import hardware
    from opentrain.recipes.models import serve_context

    ctx = int(max_len or settings.get("serve_max_model_len") or serve_context(model))
    need = hardware.serve_memory(model, ctx)
    said = (f"~{need['need_gb']:.0f} GB: {need['weights_gb']:.0f} GB of weights and {need['kv_gb']:.1f} GB of KV "
            f"cache for a {ctx}-token context" + "".join(f"; {a}" for a in need["assumed"]))
    for n in (1, 2, 4, 8):
        fits = [g if n == 1 else f"{g}:{n}" for g in SERVE_GPUS if hardware.serve_fits(g, n, need)]
        if fits:
            gpus = hardware.by_peak(fits)
            where = (f"{'one GPU' if n == 1 else f'{n} GPUs together (vLLM tensor parallel)'}; by published peak "
                     "compute, with $/h: " + ", ".join(f"{g} ${rate(g) * 3600:.2f}" for g in gpus)
                     + f". With no serve gpu set it starts on {gpus[0]} (highest peak; nothing measured)")
            return {"gpus": gpus, "count": n, "need_gb": round(need["need_gb"], 1), "context": ctx,
                    "assumed": need["assumed"], "note": f"serving {model} needs {said}: {where}"}
    raise ModalError(f"serving {model} needs {said}: more than 8 GPUs hold. Serve it from a provider that hosts it, "
                     "or a quantized build of it")


def serve_gpu(model: str, choice: str | list[str] | None = None, ctx: int | None = None) -> list[str]:
    """The GPUs that serve ``model``, in order of preference: ``choice`` when given (the Trainfile's
    ``serve gpu``: a list, or text like ``L40S or H100``, ``H100:2``), else the ones its deployed server runs on
    (its record), else the ones that hold it (``serve_fit``). Every serving path (a server, a batched eval or
    sample, their prices) takes its GPUs from here, so each is checked against the model's size as the Hub gives
    it (``fit_gpus``), for ``ctx`` tokens of context (unset: the server's own, ``serve_max_model_len`` first)."""
    if choice:
        if isinstance(choice, str):
            from opentrain.kernel.trainfile import gpu_list

            choice = gpu_list(choice)
        return fit_gpus(model, list(choice), chosen=True, ctx=ctx)
    if ctx is None and (ran := (_deployments().get(model) or {}).get("gpu")):
        return list(ran)  # where its server was placed: a server that runs there is not asked to move
    return fit_gpus(model, serve_fit(model, ctx)["gpus"], chosen=False, ctx=ctx)


def fit_gpus(base: str, gpus: list[str], chosen: bool, ctx: int | None = None) -> list[str]:
    """The GPUs in ``gpus`` that hold ``base`` (its size as the Hub gives it: ``hardware.serve_memory``). A chosen
    GPU that cannot hold it is left out and said; when none can, ``ModalError`` says what would (a server that
    cannot load its weights fails after its cold start, every time). When the model's size is unknown, chosen GPUs
    are kept as they are (nothing to check them against), and with no choice ``ModalError`` asks for one: GPUs
    picked for a guessed size are a guess."""
    from opentrain.kernel import settings
    from opentrain.recipes import hardware
    from opentrain.recipes.models import serve_context

    ctx = int(ctx or settings.get("serve_max_model_len") or serve_context(base))
    need = hardware.serve_memory(base, ctx)
    if need["assumed"]:
        if chosen:
            return gpus
        raise ModalError(f"{base}'s size is unknown ({need.get('unknown_because') or 'not on the Hub'}), so "
                         "which GPUs hold it is not known. Find its size (its model card, the Hub page's files), "
                         "then give the GPU to serve it on (gpu, or the Trainfile's `serve gpu`, e.g. H200 or "
                         "H200:2), or check the id")
    if not chosen:
        return gpus  # serve_fit's own list: every one holds it
    hold = [g for g in gpus if hardware.serve_fits(g, gpu_count([g]), need)]
    said = f"~{need['need_gb']:.0f} GB ({need['weights_gb']:.0f} GB of weights, {need['kv_gb']:.1f} GB of KV cache)"
    if not hold:
        try:
            what = serve_fit(base, ctx)["note"]
        except ModalError as exc:
            what = str(exc)
        raise ModalError(f"{' or '.join(gpus)} cannot hold {base}: it needs {said}. {what}")
    if len(hold) < len(gpus):
        from opentrain.kernel.progress import say

        say(f"serving {base}: left out {', '.join(g for g in gpus if g not in hold)}, which cannot hold its "
            f"{said}; it runs on {' or '.join(hold)}")
    return hold


def gpu_count(gpus: str | list[str] | None) -> int:
    """How many GPUs one container gets (``H200:2`` -> 2): the first choice's, which every fallback shares."""
    g = str((gpus[0] if gpus else "") if isinstance(gpus, list) else (gpus or ""))
    return int(g.split(":")[1]) if ":" in g else 1


def rate(gpu: str | list[str]) -> float:
    """$/s for a GPU (``L40S``, ``H100:2``) or, for a list, the dearest one (an upper bound)."""
    if isinstance(gpu, list):
        return max(rate(g) for g in gpu)
    return RATES[gpu.split(":")[0]] * int(gpu.split(":")[1] if ":" in gpu else 1) + CPU_RATE


def device_gpu(name: str) -> str | None:
    """Modal's name for the GPU torch reports (``NVIDIA A100-SXM4-80GB`` -> ``A100-80GB``)."""
    n = name.upper()
    for key, test in (("B200", "B200"), ("H200", "H200"), ("H100", "H100"), ("L40S", "L40S"), ("A10", "A10G"),
                      ("L4", "L4"), ("T4", "T4")):
        if test in n:
            return key
    if "A100" in n:
        return "A100-80GB" if "80" in n else "A100-40GB"
    if n.endswith(" A10") or "A10 " in n:
        return "A10"
    return None


def configured() -> tuple[bool, str]:
    if os.environ.get("MODAL_TOKEN_ID") and os.environ.get("MODAL_TOKEN_SECRET"):
        return True, "MODAL_TOKEN_ID"
    cfg = Path(os.environ.get("MODAL_CONFIG_PATH") or Path.home() / ".modal.toml")
    if cfg.is_file():
        text = cfg.read_text()
        prof = os.environ.get("MODAL_PROFILE") or next(
            (m.group(1) for m in re.finditer(r"^\[(.+?)\]\s*$((?:\n(?!\[).*)*)", text, re.M)
             if re.search(r"^active\s*=\s*true", m.group(2), re.M)), None)
        return True, f"~/.modal.toml{f' (profile {prof})' if prof else ''}"
    return False, "not signed in: run `modal setup`, or connect Modal in Settings with token_id:token_secret"


def load_app(**env: str):
    """Import the Modal app module with this configuration (a fresh module each time)."""
    for k, v in {"OT_VLLM": SERVE_VLLM, **env}.items():
        os.environ[k] = v
    spec = importlib.util.spec_from_file_location("opentrain_modal", APP_FILE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["opentrain_modal"] = mod
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ training


class ModalBackend:
    name = "modal"

    def __init__(self, state: Path):
        self.state = Path(state)
        self.store = JobStore(state)

    def available(self) -> tuple[bool, str]:
        if missing_modules("modal"):
            return False, "missing modal: pip install 'opentrain-cli[modal]'"
        ok, how = configured()
        return (True, f"ready ({how})") if ok else (False, how)

    def estimate(self, spec: TrainSpec) -> float:
        """The dollars counted for the run while it runs: see ``quote``. The job reports the real cost."""
        return self.quote(spec)["usd"]

    def quote(self, spec: TrainSpec, smoke: dict[str, Any] | None = None) -> dict[str, Any]:
        check("modal", spec)
        return quote(spec, smoke, jobs=self.jobs())

    def jobs(self) -> list[dict[str, Any]]:
        """This project's job records (what its runs measured, and any default that failed before training)."""
        try:
            return self.store.jobs()
        except (OSError, ValueError):
            return []

    def launch(self, spec: TrainSpec) -> str:
        check("modal", spec)
        ok, why = self.available()
        if not ok:
            raise RuntimeError(f"modal backend unavailable: {why}")
        if not Path(spec.data).is_file():
            raise FileNotFoundError(f"training data {spec.data} does not exist")
        jobs = self.jobs()
        if not named(spec):  # the default framework where it runs the job as asked, as the estimate said
            spec, _ = resolved(spec, "modal", _rows(spec.data), jobs)
        gpus = job_gpus(spec, jobs)
        if ranked(spec):
            try:  # the GPUs that hold it, in the order of the quote the run was priced and held by
                gpus = list(spec.extra.get("gpu_order") or quote(spec, jobs=jobs)["gpus"])
            except ValueError:
                pass
        fw = framework_of(spec, "modal")
        how = "" if fw == "own" else f"{fw} (default) " if chosen_by_default(spec) else fw + " "
        from opentrain.serve.modal_account import active

        account = active()  # the worker, and each modal command it runs, stays with it through a later switch
        job = self.store.new(self.name, spec, detail=f"starting {how}on Modal ({gpus[0]})", gpu=gpus, framework=fw,
                             modal_profile=account)
        self.store.spawn("opentrain.recipes.backends.modal_backend", job["job_id"],
                         env={"MODAL_PROFILE": account} if account else None)
        return job["job_id"]

    def status(self, job_id: str) -> JobStatus:
        return self.store.status(job_id)

    def cancel(self, job_id: str) -> None:
        """Ask the worker to stop the app. A worker that is gone cannot: stop the app from here."""
        from opentrain.recipes.backends import pid_alive

        self.store.request_cancel(job_id)
        job = self.store.load(job_id)
        if job["state"] not in ("succeeded", "failed", "cancelled") and job.get("modal_app") \
                and not pid_alive(job.get("pid")):
            from opentrain.serve.gpus import release_job, write_release

            rec = release_job(job, log=lambda line: self.store.log(job["job_id"], line))
            # cancelled either way (nothing follows the job any more); the release says whether the app stopped
            write_release(self.store, job["job_id"], rec, state="cancelled",
                              detail="cancelled; the Modal app was stopped from here" if rec["state"] != "failed"
                              else f"cancelled, but {rec['evidence']}: it may still be billing (opentrain gpus --stop)")

    def stop_early(self, job_id: str) -> bool:
        """End at the next step and keep the adapter (the person asked it to stop); False if it could not ask."""
        from opentrain.serve.modal_account import using

        with using(self.store.load(job_id).get("modal_profile")):
            return request_stop(job_id)


def job_gpus(spec: TrainSpec, jobs: list[dict[str, Any]] | None = None) -> list[str]:
    """The GPUs a job asks Modal for, in order: the framework's choice, or one sized for OpenTrain's loop (by what a
    run of it measured in this project, ``jobs``, when one did)."""
    from opentrain.recipes.hardware import measured_need

    fw = external(framework_of(spec, "modal"))
    if fw:
        return fw.gpus(spec, jobs)
    if spec.extra.get("gpu"):  # the person's choice (``train gpu`` or job_start's gpu): one name or a list
        g = spec.extra["gpu"]
        if isinstance(g, str):
            from opentrain.kernel.trainfile import gpu_list

            return gpu_list(g)
        return list(g)
    return loop_gpu(spec.base_model, spec.method, spec.extra.get("teacher"), spec.max_tokens, _seq_tokens(spec),
                    measured=measured_need(jobs, spec.base_model, spec.method, "own", spec.max_tokens),
                    rollouts=spec.extra.get("rollouts"))


def _seq_tokens(spec: TrainSpec) -> int | None:
    """The longest sequence a sampling method trains on: a prompt (room for 2048 tokens) and its sampled answer."""
    if spec.method == "sft":
        return None
    from opentrain.recipes.backends.gpu_train import settings

    return int(settings({"method": spec.method, "extra": spec.extra})["max_new_tokens"]) + 2048


def _rows(path: Path) -> list[dict[str, Any]]:
    return jsonl.read(path)


def is_trace(row: dict[str, Any]) -> bool:
    """An agent trace: several assistant turns (tool calls between them). Every one is trained on."""
    return sum(1 for m in row.get("messages") or [] if m.get("role") == "assistant") > 1


def template_rows(spec: TrainSpec, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``rows`` stamped with the run's ``chat_template_kwargs``, which every renderer reads from the row, so
    none falls back to the template's default (Qwen3/3.5: thinking on)."""
    kw = spec_template_kwargs(spec)
    return [{**r, "chat_template_kwargs": kw} for r in rows] if kw else rows


def sft_row(row: dict[str, Any]) -> dict[str, Any]:
    """What the Modal trainer gets for one example: a prompt-completion pair (loss on the answer),
    or, for an agent trace or a masked session, the whole conversation (loss on every assistant turn not
    marked ``train: false``; see ``gpu_train.trace_tokens``). The row's ``chat_template_kwargs`` go with it."""
    if whole(row):
        from opentrain.recipes.backends.tinker import hf_messages

        out: dict[str, Any] = {"messages": hf_messages(row["messages"])}
        if row.get("tools"):
            out["tools"] = row["tools"]
        if "advantage" in row:  # agent RL: the attempt's weight
            out["advantage"] = float(row["advantage"])
        if row.get("chat_template_kwargs"):
            out["chat_template_kwargs"] = dict(row["chat_template_kwargs"])
        return out
    return prompt_completion(row)


def loop_row(row: dict[str, Any], method: str) -> dict[str, Any]:
    """A row as OpenTrain's own loop takes it for a sampling ``method``. Distillation needs no reference answer (the
    teacher scores what the student says), so for it a row may be a prompt alone."""
    msgs = row.get("messages") or []
    if method == "opd" and msgs and msgs[-1].get("role") != "assistant":
        return {**prompt_completion({**row, "messages": [*msgs, {"role": "assistant", "content": ""}]}), "completion": []}
    return prompt_completion(row)


def prompt_completion(row: dict[str, Any]) -> dict[str, Any]:
    """A chat example as TRL's prompt-completion pair: the loss falls on the last assistant turn only,
    for any chat template (no generation markers needed). ``chat_template_kwargs`` (the thinking switch) is
    TRL's per-example field: without it TRL renders the template's default."""
    from opentrain.recipes.backends.tinker import hf_messages

    msgs = hf_messages(row["messages"])
    if not msgs or msgs[-1].get("role") != "assistant":
        raise ValueError("a training example must end with the assistant's answer")
    out = {"prompt": msgs[:-1], "completion": msgs[-1:]}
    if row.get("tools"):
        out["tools"] = row["tools"]
    if row.get("chat_template_kwargs"):
        out["chat_template_kwargs"] = dict(row["chat_template_kwargs"])
    return out


FOLLOW_SILENCE = 3 * 3600  # following by polling: give up after this long with no new event
# Before the container says it started: Modal restarts a container that crashes at startup, without end and
# without telling the client, so the job would sit at "starting". Every STARTUP_LOOK seconds the app's own log
# is read; STARTUP_CRASHES containers that crashed the same way end the job with Modal's message. A slow image
# build or a long queue for a GPU crashes nothing, so it only shows in the job's detail.
STARTUP_LOOK, STARTUP_CRASHES = 120, 3
_EXC = re.compile(r"^(?:[\w.]+\.)?\w*(?:Error|Exception|Exit|Interrupt)\b:?.*")


def startup_crashes(log: str) -> tuple[int, str]:
    """From ``modal app logs --show-container-id``: how many containers crashed, and the last one's exception, else
    the last line it printed (what refused to start may be no Python at all)."""
    crashed: dict[str, str] = {}
    last: dict[str, str] = {}
    said: dict[str, str] = {}
    for line in log.splitlines():
        cid, _, text = line.partition(" ")
        if not cid.startswith("ta-"):
            continue
        text = text.strip()
        if _EXC.match(text):
            last[cid] = text
        elif text.startswith("Runner failed with exit code"):
            crashed[cid] = last.get(cid) or (f"{said[cid]} ({text})" if cid in said else text)
        elif text:
            said[cid] = text[:300]
    return len(crashed), (list(crashed.values())[-1] if crashed else "")


def _app_log(app_id: str) -> str:
    from opentrain.serve.modal_account import cli_env

    try:
        return subprocess.run([sys.executable, "-m", "modal", "app", "logs", app_id, "--show-container-id",
                               "-n", "400"], capture_output=True, text=True, timeout=60, env=cli_env()).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


GUARD_S = 10


def _at_limit(store: JobStore, jid: str, st: dict[str, Any], cost: float, room: float | None) -> tuple[float, float] | None:
    """``(the chat's total, the person's limit)`` once this run, at ``cost`` so far, takes its chat to the limit;
    None before, and with no limit. Every running job of the chat counts at what it has cost so far
    (``spend.live_total``), so runs going at once never pass the limit together; read again each GUARD_S, so a
    limit the person changes applies. A job with no record of its chat falls back to the ``room`` it started with."""
    if time.time() - st.get("limit_read", 0.0) >= GUARD_S or "limit" not in st:
        spend = store.load(jid).get("spend") or {}
        if spend.get("run_id") and spend.get("reservation"):
            from opentrain.kernel.spend import live_total

            seen = live_total(store.root.parent, spend["run_id"], spend["reservation"], cost)
            st["limit"], st["others"] = (None, 0.0) if seen is None else (seen[1], seen[0] - cost)
        else:
            st["limit"], st["others"] = room, 0.0
        st["limit_read"] = time.time()
    if st["limit"] is None or cost + st["others"] < st["limit"] - 1e-9:
        return None
    return round(cost + st["others"], 4), st["limit"]


STOP_LEAD_S = 120.0
"""How long before the limit a run is asked to end at its next step: it looks for the ask every few seconds, then has
a step to finish and an adapter to save, and at the limit itself the GPU stops whatever it is doing."""


def _nears_limit(st: dict[str, Any], cost: float) -> tuple[float, float] | None:
    """``(the chat's total, the limit)`` once this run should be asked to stop so its adapter is saved by the time the
    limit is reached: ``STOP_LEAD_S`` before it, or the last tenth of what the run may spend when that is less. Reads
    what ``_at_limit`` last read."""
    if st.get("limit") is None:
        return None
    lead = min(st["per_s"] * STOP_LEAD_S, 0.1 * max(0.0, st["limit"] - st["others"]))
    return (round(cost + st["others"], 4), st["limit"]) if cost + st["others"] >= st["limit"] - lead - 1e-9 else None


def _limit_note(total: float, cap: float, cost: float) -> str:
    return (f"this chat is at the ${cap:.2f} spend limit the person set (${total:.2f} across its work, this run "
            f"${cost:.2f})")


def _guard(store: JobStore, jid: str, st: dict[str, Any], cap: float | None, done: threading.Event) -> None:
    """Between the run's own events (an image build, a model download, a long RL round): a cancel stops the app
    within seconds, and so does the person's spend limit, priced by the GPU's clock rather than by the next event.
    ``cap``: the room the run started with, used only when the job has no record of its chat (``_at_limit``)."""
    while not done.wait(GUARD_S):
        if st.get("released"):
            return
        if store.cancel_requested(jid):
            store.log(jid, "cancelled; stopping the Modal app")
            st["cancelled_by_guard"] = True
            release(st, store, jid)
            return
        if not st.get("started"):
            continue
        cost = (time.time() - st["started"]) * st["per_s"] + st["pre_usd"]
        reached = _at_limit(store, jid, st, cost, cap)
        if not st.get("at_limit"):
            if not (near := _nears_limit(st, cost)):
                continue
            st["at_limit"] = True
            st["stop_note"] = _limit_note(*near, cost)
            store.log(jid, st["stop_note"] + "; stopping at the next step and keeping the adapter")
            request_stop(jid)
        elif reached:
            # no step came to stop at: the limit is a guarantee, so the GPU stops now
            st["limit_failure"] = f"stopped at the person's ${reached[1]:.2f} spend limit before a step could save"
            store.log(jid, st["limit_failure"])
            release(st, store, jid)
            return


def partial_run(ev: dict[str, Any], st: dict[str, Any]) -> dict[str, Any] | None:
    """How a run that saved its adapter fell short of its planned steps, else None, from what the run itself
    recorded: the steps it did against the steps it planned, any ``stopped_*`` flag its trainer sent, and the last
    thing it logged about stopping as the reason. Said in the job's state and on its version, so a part-trained
    adapter is never reported as a finished run."""
    step = int(ev.get("step") or st.get("last_step") or 0)
    total = int(ev.get("total") or st.get("total_steps") or 0)
    stopped = any(k.startswith("stopped") and v for k, v in ev.items())
    if not stopped and not (step and total and step < total):
        return None
    why = str(st.get("stop_note") or st.get("last_note") or "").strip() or None
    at = f"step {step}/{total}" if step and total else f"step {step}" if step else "an early step"
    return {"step": step or None, "of": total or None, "why": why,
            "progress": round(step / total, 4) if step and total else 1.0,
            "note": f"stopped at {at}" + (f" ({why})" if why else "")}


def _remote_failure(exc: BaseException) -> bool:
    """A failure of the function on Modal (it timed out, crashed, was cancelled), not a dropped connection: no
    event will ever follow it."""
    try:
        import modal.exception as me
    except ImportError:
        return False
    kinds = tuple(getattr(me, n) for n in ("FunctionTimeoutError", "RemoteError", "ExecutionError", "InputCancellation",
                                           "UserCodeException", "ImageBuildError", "ResourceExhaustedError",
                                           "InternalFailure") if hasattr(me, n))
    return isinstance(exc, kinds)


def _watch_startup(store: JobStore, jid: str, st: dict[str, Any], done: threading.Event) -> None:
    """Until the container starts: end the job with Modal's own words when its containers keep crashing."""
    t0 = time.time()
    while not done.wait(STARTUP_LOOK):
        if st.get("started") or not st.get("app"):
            return
        n, why = startup_crashes(_app_log(st["app"]))
        mins = round((time.time() - t0) / 60)
        if n >= STARTUP_CRASHES:
            st["startup_failure"] = f"{n} Modal containers crashed while starting, before training began: {why}"
            store.log(jid, st["startup_failure"])
            stop_app(st["app"])  # ends the wait for the stream; run() raises with this message
            return
        if n:
            store.update(jid, detail=f"starting for {mins} min; {n} container crash(es) so far: {why[:160]}")
        else:
            store.update(jid, detail=f"starting for {mins} min (image build or a queue for the GPU)")


def _budget_seconds(cap: float | None, gpus: list[str]) -> str:
    """Modal's time limit for a run that may spend ``cap`` (what the chat had left under the person's limit;
    None: no limit, only the hang limit applies). Modal fixes it before it picks the GPU, so it is the time
    ``cap`` buys on the cheapest listed GPU: the longest the run could go before reaching it. A dearer GPU
    reaches ``cap`` sooner, and the spend guard (``_guard``), which prices the GPU the run got, stops it there."""
    if cap is None:
        return ""
    seconds = int(float(cap) / min(rate(g) for g in gpus))
    if seconds < 1:
        raise ModalError("training budget cannot cover a second on the selected GPU")
    return str(seconds)


_OOM = re.compile(r"out of memory|OutOfMemory|CUDA error: out of memory|Killed", re.I)
_DATA = re.compile(r"\b(rows?|training set|dataset|grader|single-turn|answer tokens|teacher|lora_target|"
                   r"extra\.packages|spend limit)\b", re.I)
"""Failures the own loop would hit as well (the data, the grader, the person's pins or limit): never a reason to
retry on another loop."""


def fallback_reason(job: dict[str, Any], exc: BaseException) -> str | None:
    """The first line of why a default framework's job failed, when it failed before its first training step for a
    reason of its own (installing, importing, loading or compiling): the own loop then runs it once instead. None
    for a framework the job named, a job that trained a step, ran out of memory, or failed on its data."""
    extra = (job.get("spec") or {}).get("extra") or {}
    if not extra.get("framework_default") or job.get(FALLBACK_KEY) or job.get("state") == "cancelled":
        return None
    if (job.get("runtime") or {}).get("clock") or job.get("progress") or job.get("loss") is not None:
        return None
    text = str(exc)
    if _OOM.search(text) or _DATA.search(text):
        return None
    return next((ln.strip() for ln in text.splitlines() if ln.strip()), type(exc).__name__)[:300]


def run(store: JobStore, job: dict[str, Any]) -> None:
    """Train the job on Modal. A default framework that fails before its first step (``fallback_reason``) is
    retried once on OpenTrain's own loop, in the same job: the job and its result say so."""
    try:
        _run(store, job)
    except Exception as exc:  # noqa: BLE001 - an image that would not build fails here too, before any app
        jid = job["job_id"]
        now = store.load(jid)
        why = fallback_reason(now, exc)
        if why is None or store.cancel_requested(jid):
            raise
        from dataclasses import replace

        spec = spec_from_dict(now["spec"])
        # An empty framework means "the default" again, which would pick the framework that just failed: the rerun
        # asks for the own loop by name.
        own = replace(spec, framework="", extra={**{k: v for k, v in spec.extra.items()
                                                    if k not in ("framework", "framework_default")}, "own_loop": True})
        gpus = job_gpus(own, store.jobs())
        if ranked(own):
            try:
                gpus = quote(own, jobs=store.jobs())["gpus"]
            except ValueError:
                pass
        note = f"{spec.framework} failed before training: {why}; retried with own loop"
        store.log(jid, note)
        store.update(jid, spec=spec_to_dict(own), framework="own", gpu=gpus, modal_app=None, modal_call=None,
                     detail=f"{note} · starting on Modal ({gpus[0]})",
                     **{FALLBACK_KEY: {"from": spec.framework, "to": "own", "error": why, "note": note}})
        _run(store, store.load(jid), carried_usd=float(now.get("cost_usd") or 0.0), launch=2)


def _trained_with(spec: TrainSpec, job: dict[str, Any]) -> str:
    """What the job's status says trained it: ``trained with unsloth (default)``, or the own loop after a default
    that failed before training."""
    fw = framework_of(spec, "modal")
    if fw != "own":
        return f"trained with {fw}" + (" (default)" if chosen_by_default(spec) else "")
    fb = job.get(FALLBACK_KEY) or {}
    return f"trained with own loop ({fb['note']})" if fb.get("note") else "trained with own loop"


def _run(store: JobStore, job: dict[str, Any], carried_usd: float = 0.0, launch: int = 1) -> None:
    """One launch of the job on Modal. ``launch``: 1, or 2 for the relaunch on the own loop; the job's event log
    keeps every launch's events, and this one follows only its own (``EventLog``)."""
    import modal

    jid = job["job_id"]
    spec = spec_from_dict(job["spec"])
    gpus = job.get("gpu") or job_gpus(spec)
    gpus = [gpus] if isinstance(gpus, str) else gpus
    budget = _budget_seconds(spec.extra.get("spend_limit_usd"), gpus)
    fw = external(framework_of(spec, "modal"))
    pins = [str(p).strip() for p in spec.extra.get("packages") or [] if str(p).strip()]
    if fw:  # another framework's loop: its runner reads the rows as they are
        rows = template_rows(spec, _rows(spec.data))
        image = fw.image()
        if pins:
            from opentrain.recipes.deps import with_packages

            image = {**image, "pip": list(with_packages(image["pip"], pins))}
        mod = load_app(OT_MODAL_MODE="framework", OT_FW=json.dumps(image), OT_FW_GPU=json.dumps(gpus),
                       OT_PACKAGES="[]", OT_BUDGET_SECONDS=budget)
        fn = mod.train
        stack = list(image["pip"])
    else:
        rows = [sft_row(r) if spec.method == "sft" else loop_row(r, spec.method)
                for r in template_rows(spec, _rows(spec.data))]
        # a GPU the person named is that GPU: Modal may otherwise run an H100 request on an H200 ("H100!" pins it)
        ask = [g + "!" if g == "H100" and spec.extra.get("gpu") else g for g in gpus]
        mod = load_app(OT_MODAL_MODE="train", OT_TRAIN_GPU=json.dumps(ask), OT_LOOP_GPU=json.dumps(ask),
                       OT_PACKAGES=json.dumps(pins), OT_BUDGET_SECONDS=budget)
        # OpenTrain's own loop for the sampling methods, and for SFT that needs it: weighted transcripts (agent
        # RL) or a start from an earlier adapter; TRL's trainer for plain SFT
        own = spec.method != "sft" or spec.extra.get("own_loop") or spec.extra.get("init_from") or any("advantage" in r for r in rows)
        fn = mod.train_loop if own else mod.train
        stack = list(getattr(mod, "LOOP_PACKAGES" if own else "TRAIN_PACKAGES", ()) or ()) if pins else []
    if pins:
        _packages_fit(store, jid, pins, stack)
    store.log(jid, f"{len(rows)} examples; {spec.method} on {spec.base_model}"
                   f"{f' with {fw.name}' if fw else ''}; LoRA rank {spec.lora_rank}; GPU {' or '.join(gpus)}")
    # pre_usd: what came before this GPU ran: a kernel check, or an attempt on another loop that failed to start
    st: dict[str, Any] = {"gpu": gpus[0], "per_s": rate(gpus), "started": None, "seen": 0, "app": None,
                          "pre_usd": float(carried_usd), "launch": launch}
    # the function's time limit: the hang limit, or the person's limit when that buys less time (_budget_seconds)
    timeout = getattr(mod, "LOOP_TIMEOUT_S" if fw or fn is not mod.train else "TRAIN_TIMEOUT_S", None)

    def handle(ev: dict[str, Any]) -> bool:
        """Record one event; True when the job is over (done). An error event raises."""
        if ev["event"] == "out":  # a framework's own output line: not in the event log, so not counted
            said = fw.parse(ev["line"]) if fw else None
            if said and said.get("event") == "log":
                store.log(jid, said["note"])
            return False
        st["seen"] += 1
        now = ev.get("remote_at") or time.time()
        if ev["event"] == "restarted" and st["started"] and ev.get("remote_start") != st["started"]:
            # the lost container ran (and billed) until its last event: kept, as the new one is timed from its start
            st["pre_usd"] += max(0.0, (st.get("last_at") or now) - st["started"]) * st["per_s"]
        st["last_at"] = now
        if ev.get("remote_start"):
            st["started"] = ev["remote_start"]
        if ev["event"] == "started":
            st["started"] = ev.get("remote_start") or now
            dev = device_gpu(ev["gpu"]) or st["gpu"]
            # Modal's own H100 -> H200 upgrade bills as the H100 that was asked for
            st["gpu"] = "H100" if dev == "H200" and "H100" in gpus and "H200" not in gpus else dev
            requested = next((g for g in gpus if g.split(":")[0] == st["gpu"]), None)
            st["per_s"] = rate(requested or gpus)
            store.log(jid, f"container up on {ev['gpu']}: {ev['versions']}")
            store.update(jid, detail=f"loading {spec.base_model} on {ev['gpu']}", device=ev["gpu"],
                         usd_per_hour=round(st["per_s"] * 3600, 2))
        cost = round((now - st["started"]) * st["per_s"] + st["pre_usd"], 4) if st["started"] else st["pre_usd"]
        gpu = st["gpu"]
        if ev["event"] in ("started", "step", "settings", "notice") or ev.get("match"):  # what the run measured about itself
            from opentrain.recipes.backends.runtime import fold

            store.update_with(jid, lambda j: {"runtime": fold(j.get("runtime") or {}, ev, gpu=gpu,
                                                              usd_per_hour=round(st["per_s"] * 3600, 4))})
        if ev["event"] == "notice":
            store.log(jid, f"notice: {ev.get('text')}")
        elif ev["event"] == "settings":
            store.log(jid, "runs with " + ", ".join(f"{k} {v}" for k, v in (ev.get("settings") or {}).items()
                                                     if k != "trials" and v is not None))
        cap = spec.extra.get("spend_limit_usd")
        if st["started"]:
            _at_limit(store, jid, st, cost, None if cap is None else float(cap))
        near = _nears_limit(st, cost) if st["started"] else None
        if near and not st.get("at_limit"):
            # the limit the person set is a guarantee: stop at the next step and keep the adapter
            st["at_limit"] = True
            st["stop_note"] = _limit_note(*near, cost)
            store.log(jid, st["stop_note"] + "; stopping at the next step and keeping the adapter")
            if not request_stop(jid):
                release(st, store, jid)
        if ev["event"] == "step":
            total = ev["total"] or 1
            extra = {k: ev[k] for k in ("reward", "kl") if k in ev}
            shown = (f" · reward {ev['reward']:.0%}" if "reward" in ev else "") + (
                f" · kl {ev['kl']:.3f}" if "kl" in ev else "")
            from opentrain.recipes.backends.algorithm import metrics_of

            st["last_step"], st["total_steps"] = ev["step"], ev["total"]
            store.update(jid, progress=round(ev["step"] / total, 4), loss=ev["loss"], cost_usd=cost,
                         detail=f"step {ev['step']}/{total} · loss {ev['loss']:.3f}{shown} · {gpu}", **extra,
                         metrics=metrics_of(ev))
            store.log(jid, f"step {ev['step']}/{total} loss {ev['loss']:.4f}"
                           + "".join(f" {k}={v}" for k, v in extra.items()) + (f" ({ev['note']})" if ev.get("note") else ""))
        elif ev["event"] == "log":
            st["last_note"] = ev["note"]
            store.log(jid, ev["note"])
            from opentrain.recipes.backends.algorithm import facts_of

            store.update(jid, detail=f"{ev['note']} · {gpu}", cost_usd=cost, **facts_of(ev))
        elif ev["event"] == "checkpoint":  # a resumable save on the volume: what a failed run can go on from
            from opentrain.recipes.backends.checkpoints import save_record, saved_note

            store.log(jid, f"{saved_note(ev['step'])} ({ev['path']})")
            store.update(jid, **save_record(ev["step"], ev["path"], spec.extra), cost_usd=cost)
        elif ev["event"] == "restarted":  # Modal ran the input again in a new container: a fact on the job
            store.log(jid, ev.get("note") or f"Modal started this job's function again (start {ev.get('attempt')})")
            store.update_with(jid, lambda j: {"provider_events": [*(j.get("provider_events") or []), {
                "kind": "restarted", "attempt": ev.get("attempt"), "at": now, "text": ev.get("note") or ""}][-20:]})
            store.update(jid, detail=f"{ev.get('note') or 'restarted on Modal'} · {gpu}", cost_usd=cost)
        elif ev["event"] == "error":
            if ev.get("trace"):
                store.log(jid, ev["trace"])
            raise ModalError(ev["error"])
        elif ev["event"] == "done":
            store.log(jid, f"adapter saved on the opentrain volume: {ev['adapter']} ({ev['seconds']}s)")
            if ev.get("rounds"):
                store.update(jid, rounds=ev["rounds"])
            from opentrain.recipes.backends.checkpoints import cap_note

            capped = cap_note(ev.get("step") or 0)
            if budget and int(budget) == timeout:  # the person's limit set the time cap, not the hang limit
                capped += f" (the time the ${float(cap):.2f} left under the person's spend limit buys)"
            part = partial_run(ev, st)
            layers = ev.get("adapter_layers") or {}
            if layers.get("note"):
                store.log(jid, layers["note"])
            said = _trained_with(spec, job) + (f" · {layers['note']}" if layers.get("ok") else "")
            warn = f"Warning: {layers['note']} · " if layers.get("ok") is False else ""
            early = (f"{part['note']}" + (f"; {capped}" if ev.get("stopped_at_cap") else "") + ", adapter kept · "
                     if part else f"{capped} · " if ev.get("stopped_at_cap") else "")
            store.update(jid, state="succeeded", progress=part["progress"] if part else 1.0,
                         checkpoint=f"modal://{jid}", cost_usd=cost,
                         adapter_rank=spec.lora_rank, stopped_early=bool(ev.get("stopped_early")),
                         **({"partial": {k: part[k] for k in ("step", "of", "why")}} if part else {}),
                         **({"adapter_layers": {k: layers[k] for k in ("ok", "matched", "of", "renamed", "note")
                                                if k in layers}} if layers else {}),
                         trained_with=said.split(" · ")[0],
                         detail=f"{warn}{early}done in {round(ev['seconds'] / 60, 1)} min on {gpu} · ${cost:.2f} · "
                                f"{said}")
            return True
        return False

    def cancelled() -> bool:
        if not store.cancel_requested(jid):
            return False
        store.log(jid, "cancelled; stopping the Modal app")
        release(st, store, jid)
        cost = round((time.time() - st["started"]) * st["per_s"] + st["pre_usd"], 4) if st["started"] else st["pre_usd"]
        store.update(jid, state="cancelled", cost_usd=cost, detail="cancelled; no adapter saved")
        return True

    from opentrain.serve.gpus import release_record, remember
    from opentrain.serve.modal_account import sdk

    # Every way out of here stops the app: the stream ending, an error, a cancel, the worker being told to
    # stop (SIGTERM). Only a lost stream hands over to _follow, and the app is stopped when that ends too.
    try:
        try:
            with modal.enable_output(), mod.app.run(detach=True, **sdk()):
                st["app"] = mod.app.app_id
                remember("modal", "training", st["app"], name="opentrain-train", job_id=jid,
                         state_dir=str(store.root.parent), usd_per_hour=round(st["per_s"] * 3600, 2))
                store.update(jid, modal_app=st["app"], release=release_record(
                    "pending", f"Modal app {st['app']} is held by this job until it ends"))
                watch = threading.Event()
                threading.Thread(target=_watch_startup, args=(store, jid, st, watch), daemon=True).start()
                cap = spec.extra.get("spend_limit_usd")
                threading.Thread(target=_guard, args=(store, jid, st, None if cap is None else float(cap), watch),
                                 daemon=True).start()
                try:
                    if not fw:
                        st["pre_usd"] += _kernels_ready(store, jid, mod, spec)
                    if hasattr(fn, "spawn"):
                        # spawned, then followed through its event log: the run goes on when this machine
                        # sleeps or loses its network (a streamed call is cancelled when the client goes quiet)
                        call = fn.spawn(jid, {**spec_to_dict(spec), "launch": launch}, rows)
                        store.update(jid, modal_call=getattr(call, "object_id", None))
                        _follow(store, jid, st, handle, cancelled, call=call)
                    else:
                        for ev in fn.remote_gen(jid, {**spec_to_dict(spec), "launch": launch}, rows):
                            if handle(ev) or cancelled():
                                break
                        else:
                            if not _stopped_here(store, jid, st):
                                raise ModalError("the Modal app ended without saving an adapter")
                finally:
                    watch.set()
            return
        except ModalError:
            raise
        except Exception as exc:  # noqa: BLE001 - a dropped connection; the detached job goes on
            if _stopped_here(store, jid, st):
                return
            if not st["app"]:
                raise
            if _remote_failure(exc):
                raise ModalError(f"the run failed on Modal ({type(exc).__name__}: {str(exc)[:500]})") from None
            store.log(jid, f"lost the stream from Modal ({type(exc).__name__}: {exc}); the job keeps running "
                           "there, following its event log instead")
        _follow(store, jid, st, handle, cancelled)
    except ModalError:
        _final_cost(store, jid, st)  # a failed run still cost what its GPU ran for
        raise
    finally:
        release(st, store, jid)


def _stopped_here(store: JobStore, jid: str, st: dict[str, Any]) -> bool:
    """When a watcher of this worker stopped the app: True for a cancel (the job is marked cancelled); a start-up
    that kept crashing or the person's spend limit raises with what happened."""
    if why := st.get("startup_failure") or st.get("limit_failure"):
        raise ModalError(why)
    if st.get("cancelled_by_guard"):
        _final_cost(store, jid, st, state="cancelled", detail="cancelled; no adapter saved")
        return True
    return False


def _final_cost(store: JobStore, jid: str, st: dict[str, Any], **more: Any) -> None:
    cost = round((time.time() - st["started"]) * st["per_s"] + st["pre_usd"], 4) if st.get("started") \
        else st.get("pre_usd", 0.0)
    try:
        store.update(jid, cost_usd=cost, **more)
    except (KeyError, OSError, ValueError):
        pass


def _packages_fit(store: JobStore, jid: str, pins: list[str], stack: list[str]) -> None:
    """A run's own versions (extra.packages), checked for free with the resolver against the image they go
    into. A conflict the resolver proves ends the run here, before anything is built or billed; a check that
    could not run says so and the run goes on."""
    from opentrain.recipes import deps

    if loose := [p for p in pins if not deps.exact(p)]:
        raise ModalError("extra.packages: pin each one exactly (name==1.2.3, or name @ <url of a fixed commit>), "
                         f"so what is checked is what runs: {', '.join(loose[:4])}")
    store.log(jid, f"this run's own versions: {', '.join(pins)}")
    r = deps.resolve(stack)
    if r.get("ok") is False:
        raise ModalError(f"extra.packages: with this image's other pins, {deps.said(r)}. `recipe deps` checks "
                         "a set for free")
    store.log(jid, "packages checked with the resolver: " + deps.said(r, tuple(deps.name(p) for p in pins)))


def _kernels_ready(store: JobStore, jid: str, mod: Any, spec: Any) -> float:
    """Before the GPU starts: find the kernel packages the model's fast paths run on and build any this image
    lacks, once (``fastpath``; on a CPU container). A model checked before on this image is not checked again.
    extra.kernels "off" skips it, "refresh" rebuilds at the newest releases. A failure here never stops the run:
    the model trains on transformers' own PyTorch fallback, and the run's notices and speed say so. Returns what
    the check cost, which the job's cost includes."""
    from opentrain.recipes.backends import fastpath

    how = spec.extra.get("kernels")
    if how == "off" or not hasattr(mod, "kernels_ready"):  # an app with no build function (another framework)
        return 0.0
    image = f"torch{mod.TORCH}-transformers{mod.TRANSFORMERS}"
    state = str(store.root.parent)
    seen = None if how == "refresh" else fastpath.known(state, spec.base_model, image)
    if seen:
        store.log(jid, fastpath.said(seen))
        return 0.0
    store.update(jid, detail=f"checking which kernel packages {spec.base_model} runs on (once per model and image)")
    t0 = time.time()
    try:
        report = mod.kernels_ready.remote(spec.base_model, how == "refresh")
    except Exception as exc:  # noqa: BLE001 - the run goes on without them
        store.log(jid, f"could not check the model's kernel packages ({type(exc).__name__}: {exc}); "
                       "it trains on whatever transformers finds")
        return round((time.time() - t0) * BUILD_RATE, 4)
    for line in report.get("lines") or []:
        store.log(jid, line)
    spent = round((time.time() - t0) * BUILD_RATE, 4)  # its CPU container while it ran, no GPU
    store.update(jid, cost_usd=spent, kernels_usd=spent)
    store.log(jid, f"{fastpath.said(report)} ({round(time.time() - t0)}s, ${spent:.3f} of CPU)")
    fastpath.remember(state, spec.base_model, image, report)
    return spent


def release(st: dict[str, Any], store: JobStore, jid: str) -> None:
    """Stop the job's Modal app once, say in the job log whether its GPU is released, and write the job's
    ``release`` record (``not_needed`` when no app was started)."""
    from opentrain.serve.gpus import confirm_modal_stopped, forget, record_release, release_record, stopped_state

    if st.get("released"):
        return
    if not st.get("app"):
        try:
            if not store.load(jid).get("release"):
                store.update(jid, release=release_record("not_needed", "no Modal app was started"))
        except (KeyError, OSError, ValueError):
            pass
        return
    ok, msg = stop_app(st["app"])
    confirmed = ok
    if ok:
        ok, msg, confirmed = confirm_modal_stopped(st["app"], msg)
    st["released"] = ok
    if confirmed:
        forget(st["app"])
    record_release(store, jid, st["app"], release_record(stopped_state(ok, confirmed), msg))
    store.log(jid, ("GPU released: " + msg) if ok else
              f"{msg}. It may still be billing: run `opentrain gpus --stop`, or `modal app stop -y {st['app']}`")


def _call_state(call) -> tuple[str, Any]:
    """A spawned call's state: ("running", None), ("done", its return), ("failed", the exception)."""
    import modal.exception as me

    try:
        return "done", call.get(timeout=0)
    except me.TimeoutError as exc:
        if type(exc) is me.TimeoutError:  # not ready yet (FunctionTimeoutError, a subclass, is the call's own)
            return "running", None
        return "failed", exc
    except Exception as exc:  # noqa: BLE001 - the function failed on Modal, or the network did
        return ("failed", exc) if _remote_failure(exc) else ("running", None)  # offline: ask again later


def _follow(store: JobStore, jid: str, st: dict[str, Any], handle, cancelled, call=None) -> None:
    """Poll the job's events from the Modal Dict until it ends, riding out network errors. With the spawned
    ``call``, its end is known too: a call that ended or failed without a final event ends the job, with
    Modal's words."""
    import modal

    from opentrain.serve.modal_account import sdk

    d = modal.Dict.from_name("opentrain-events", create_if_missing=True, **sdk())
    last_new, wait, base = time.time(), 5, 5

    def drain() -> bool:
        nonlocal last_new
        n = d.get(f"{jid}/n", 0)
        while st["seen"] < n:
            ev = d[f"{jid}/{st['seen']}"]
            if (ev.get("launch") or 1) != st.get("launch", 1):  # an earlier launch's event (a failed default)
                st["seen"] += 1
                continue
            if handle(ev):
                return True  # the caller stops the app
            last_new = time.time()
        return False

    while True:
        try:
            if drain():
                return
            wait = base
        except ModalError:
            raise
        except Exception as exc:  # noqa: BLE001 - still offline: back off and try again
            store.update(jid, detail=f"reconnecting to Modal ({type(exc).__name__})")
            wait = min(wait * 2, 120)
        if cancelled():
            return
        if call is not None:
            state, got = _call_state(call)
            if state != "running":
                try:
                    if drain():  # the last events landed before the call returned
                        return
                except ModalError:
                    raise
                except Exception:  # noqa: BLE001 - what is there was read above
                    pass
                if _stopped_here(store, jid, st):
                    return
                if state == "done" and isinstance(got, dict) and got.get("event") in ("done", "error"):
                    if handle(got):
                        return
                if state == "failed":
                    raise ModalError(f"the run failed on Modal ({type(got).__name__}: {str(got)[:500]})")
                raise ModalError("the Modal app ended without saving an adapter")
        if call is None and time.time() - last_new > FOLLOW_SILENCE:
            raise ModalError(f"no news from the Modal job for {FOLLOW_SILENCE // 3600} hours; stopped it")
        time.sleep(wait)


def request_stop(job_id: str) -> bool:
    """Ask a running Modal job to end at its next step and save its adapter (see ``EventLog``)."""
    import modal

    from opentrain.serve.modal_account import sdk

    try:
        modal.Dict.from_name("opentrain-events", create_if_missing=True, **sdk())[f"{job_id}/stop"] = True
        return True
    except Exception:  # noqa: BLE001 - offline: the caller falls back to cancelling
        return False


def stop_app(app_id: str | None) -> tuple[bool, str]:
    """Stop a detached training app and say whether it worked. ``modal app stop -y``: without ``-y`` the
    CLI waits for a confirmation a detached worker (no terminal) cannot give, and stops nothing."""
    if not app_id:
        return True, "no Modal app to stop"
    from opentrain.serve.gpus import modal_stop

    return modal_stop(app_id)


# ------------------------------------------------------------------ serving


_lock = threading.Lock()
_inflight = {"n": 0}


def _account() -> str:
    """Which Modal account and environment calls go to: the token in use (the environment's, or the active or
    named profile's in ~/.modal.toml) and ``MODAL_ENVIRONMENT``. Never the secret itself."""
    token = os.environ.get("MODAL_TOKEN_ID") or ""
    if not token:
        cfg = Path(os.environ.get("MODAL_CONFIG_PATH") or Path.home() / ".modal.toml")
        try:
            text = cfg.read_text()
        except OSError:
            text = ""
        want = os.environ.get("MODAL_PROFILE")
        for m in re.finditer(r"^\[(.+?)\]\s*$((?:\n(?!\[).*)*)", text, re.M):
            if (want and m.group(1) == want) or (not want and re.search(r"^active\s*=\s*true", m.group(2), re.M)):
                tid = re.search(r'^token_id\s*=\s*"?([^"\s]+)', m.group(2), re.M)
                token = tid.group(1) if tid else m.group(1)
                break
    return f"{token}|{os.environ.get('MODAL_ENVIRONMENT', '')}"


def _deployments_path() -> Path:
    """The servers deployed in this Modal account and environment: one file each. One shared file keyed by
    model name sent a run to another environment's server on 2026-12-08 (and could reach another account's)."""
    import hashlib

    from opentrain.server.service import data_home

    if os.environ.get("OPENTRAIN_MODAL_STATE"):
        return Path(os.environ["OPENTRAIN_MODAL_STATE"])
    scope = hashlib.sha256(_account().encode()).hexdigest()[:12]
    return data_home() / "modal" / f"{scope}.json"


def _deployments() -> dict[str, Any]:
    try:
        return json.loads(_deployments_path().read_text())
    except (OSError, ValueError):
        return {}


def _save_deployments(d: dict[str, Any]) -> None:
    path = _deployments_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(d, indent=1))
    tmp.replace(path)  # a reader never sees half a file


def _state():
    """Held while the deployments file is read, changed and written (a deploy included), across threads and
    server processes: two servers adding adapters to one base each read the other's before deploying."""
    from opentrain.serve.gpus import locked

    return locked(_deployments_path())


SHARED_FOR = 6 * 3600
"""A project that used a server this recently still counts as using it: stopping it stops that project's server."""


def used_by(base: str, project: str) -> None:
    """Record that ``project`` (its state folder) uses the server for ``base``, so a stop can say whose it is."""
    with _state():
        d = _deployments()
        if not (d.get(base) or {}).get("stopped"):  # before its first deploy too: the deploy keeps it
            d.setdefault(base, {}).setdefault("users", {})[project] = time.time()
            _save_deployments(d)


def _ago(seconds: float) -> str:
    m = max(0, int(seconds // 60))
    return f"{m} min" if m < 120 else (f"{m // 60} h" if m < 2880 else f"{m // 1440} days")


LEASE_FOR = 12 * 3600
"""An eval's lease older than this is from a server that died mid-job: it no longer protects the server."""


@contextmanager
def lease(base: str, project: str, job_id: str):
    """Held while a job sends requests to the shared server for ``base``: a stop asked from another chat
    refuses while any is held (``leases``), so one chat cannot cut another's eval off mid-run."""
    with _state():
        d = _deployments()
        d.setdefault(base, {}).setdefault("leases", {})[job_id] = {"project": project, "at": time.time()}
        d[base].setdefault("users", {})[project] = time.time()
        _save_deployments(d)
    try:
        yield
    finally:
        with _state():
            d = _deployments()
            if (d.get(base) or {}).get("leases", {}).pop(job_id, None) is not None:
                _save_deployments(d)


def leases(app: str) -> dict[str, str]:
    """The jobs using the serving app ``app`` right now: job id -> its project (state folder)."""
    entry = next((v for b, v in _deployments().items() if app_name(b) == app), None) or {}
    now = time.time()
    return {j: v["project"] for j, v in (entry.get("leases") or {}).items() if now - float(v.get("at", 0)) < LEASE_FOR}


def users(app: str, since: float | None = None) -> list[str]:
    """The projects that used the serving app ``app`` in the last ``SHARED_FOR`` seconds."""
    since = since if since is not None else time.time() - SHARED_FOR
    entry = next((v for b, v in _deployments().items() if app_name(b) == app), None) or {}
    return sorted(p for p, t in (entry.get("users") or {}).items() if t >= since)


class ServerStopped(ModalError):
    """The serving app for a base was stopped (by the person, or on their behalf) or is gone from the Modal
    account. Nothing redeploys it on its own: a server someone stopped must not come back billing."""


def serving_stopped(app: str, how: str) -> str | None:
    """Record that the serving app ``app`` was stopped on purpose, so no job redeploys it unasked.
    Returns its base model (None when the app is not one OpenTrain deployed here)."""
    with _state():
        d = _deployments()
        base = next((b for b in d if app_name(b) == app), None)
        if base is None:
            return None
        d[base] = {"stopped": time.time(), "stopped_how": how}
        _live.pop(base, None)
        _gpu_of.pop(base, None)
        _ready_drop(base)
        _save_deployments(d)
        return base


def allow_redeploy(base: str) -> str | None:
    """An approved step that needs ``base`` served (an eval in the approved plan) may deploy a new server when
    the last one was stopped or is gone from the account: the approval covers the serving it needs. Forgets
    the stopped or vanished deployment, so the next ``endpoint`` deploys a fresh one; says why, or None."""
    with _state():
        d = _deployments()
        cur = d.get(base) or {}
        if cur.get("stopped"):
            ago = _ago(time.time() - float(cur["stopped"]))
            why = (f"deploying a fresh {base} server for this eval: the shared one on this Modal account was stopped "
                   f"{ago} ago ({cur.get('stopped_how') or 'on request'}), maybe from another chat")
        elif cur.get("url") and _live_url(base) not in (cur["url"], "unknown"):
            why = f"deploying a fresh {base} server for this eval: the last one is gone from this Modal account"
        else:
            return None
        d.pop(base, None)
        _save_deployments(d)
        _live.pop(base, None)
        _gpu_of.pop(base, None)
        _ready_drop(base)
        return why


def serving_start(base: str, gpu: str | list[str] | None = None) -> Endpoint:
    """Deploy the serving app for ``base`` again after it was stopped (it bills while a container is up),
    on ``gpu`` (see ``endpoint``)."""
    with _state():
        d = _deployments()
        if d.pop(base, None) is not None:
            _save_deployments(d)
        _live.pop(base, None)
        _gpu_of.pop(base, None)
    return endpoint(base, gpu=gpu)


def _ready_drop(base: str) -> None:
    for key in [k for k in _ready if app_name(base) in k[0]]:
        _ready.pop(key, None)


def serving_key() -> str:
    """The key every OpenTrain endpoint on Modal requires; generated once, kept in the auth store."""
    return serving_key_for(KEY_ENV, KEY_ID)


def modal_serve_command(base: str, adapters: dict[str, int] | None = None, gpus: list[str] | None = None) -> list[str]:
    """The server's ``vllm serve`` command on Modal (the API key is added in the container, from its secret).
    It names no adapter: every adapter on the volume loads by name on its first request, so the server is the
    base model on its GPUs and nothing else, and a newly trained model never redeploys it. ``adapters`` is kept
    for callers and records only. ``gpus``: where it runs (``serve_gpu``'s by default); several in one container
    (``H200:2``) serve it with tensor parallelism. ``OT_SERVE_EAGER=1`` skips CUDA graphs: it starts faster and
    generates far slower."""
    from opentrain.kernel import settings

    cmd = serve_command(base, runtime_adapters=True, eager=os.environ.get("OT_SERVE_EAGER") == "1",
                        max_len=settings.get("serve_max_model_len"), tensor_parallel=gpu_count(gpus or serve_gpu(base)))
    return cmd + [str(a) for a in settings.get("serve_extra_args") or []]


def serve_versions() -> tuple[str, str | None]:
    """The vLLM and transformers versions the server image installs: the settings ``serve_vllm`` and
    ``serve_transformers`` when set, else OpenTrain's tested pins (transformers None: the app's own pin)."""
    from opentrain.kernel import settings

    return settings.get("serve_vllm") or SERVE_VLLM, settings.get("serve_transformers")


def serve_signature(base: str, gpus: list[str]) -> str:
    """What a deployed server was built from: its command, versions, GPUs and idle window. A server whose
    signature differs from what the settings ask for now is replaced at the next job (its containers stopped)."""
    import hashlib

    from opentrain.kernel import settings

    doc = {"cmd": modal_serve_command(base, gpus=gpus), "versions": serve_versions(), "gpus": gpus,
           "scaledown": settings.get("serve_scaledown_seconds")}
    return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()[:16]


def deploy(base: str, adapters: dict[str, int] | None = None, gpu: str | list[str] | None = None) -> str:
    """Deploy (or redeploy) the serving app for ``base`` with these adapters on ``gpu`` (``serve_gpu``:
    None: the GPUs that hold it, highest published peak first); return its base URL."""
    from opentrain.kernel import settings
    from opentrain.recipes.models import look_up

    look_up(base)  # its context and size, read once from the Hub: the command and the GPUs follow them
    gpus = serve_gpu(base, gpu)
    vllm, transformers = serve_versions()
    env = {**os.environ, "OT_MODAL_MODE": "serve", "OT_SERVE_BASE": base, "OT_SERVE_APP_NAME": app_name(base), "OT_VLLM": vllm,
           **({"OT_TRANSFORMERS": transformers} if transformers else {}),
           "OT_SERVE_SCALEDOWN": str(settings.get("serve_scaledown_seconds")),
           "OT_SERVE_ADAPTERS": "{}", "OT_SERVE_GPU": json.dumps(gpus),  # adapters load at runtime: same image
           "OPENTRAIN_SERVE_KEY": serving_key(),
           "OT_SERVE_CMD_B64": base64.b64encode(json.dumps(modal_serve_command(base, adapters, gpus)).encode()).decode()}
    from opentrain.kernel.progress import say
    from opentrain.serve.modal_account import cli_env, sdk

    fit = "" if gpu else f" ({serve_fit(base)['note']})"
    say(f"deploying the {base} server on Modal ({' or '.join(gpus)}){fit}; the first time builds its image")
    p = subprocess.run([sys.executable, "-m", "modal", "deploy", str(APP_FILE)], env=cli_env(env), capture_output=True,
                       text=True, timeout=1800)
    if p.returncode != 0:
        say(f"modal deploy failed: {(p.stderr or p.stdout).strip()[-300:]}")
        raise ModalError(f"modal deploy failed: {(p.stderr or p.stdout).strip()[-800:]}")
    say("deployed; the server starts on the first request (weights download once per account)")
    import modal

    name = app_name(base)
    try:
        return modal.Function.from_name(name, "serve", **sdk()).get_web_url().rstrip("/")
    except Exception as exc:  # noqa: BLE001 - the SDK raises several types here
        raise ModalError(f"deployed {name}, but could not read its URL: {exc}") from None


_live: dict[str, tuple[float, str | None]] = {}
_gpu_of: dict[str, list[str]] = {}
"""The GPUs each base's server was deployed on, as ``endpoint`` last saw it (prices its answers)."""


def serving_gpu(base: str) -> list[str]:
    """The GPUs the deployed server for ``base`` runs on (its record), else what a new one would get."""
    if base not in _gpu_of:
        rec = _deployments().get(base) or {}
        if rec.get("gpu"):
            _gpu_of[base] = rec["gpu"]
    return _gpu_of.get(base) or serve_gpu(base)


def _live_url(base: str) -> str | None:
    """The serving app's URL in the Modal account in use now; None when it is not deployed there;
    "unknown" when Modal could not be asked (offline): then the remembered one is tried. Asked at
    most once a minute."""
    hit = _live.get(base)
    if hit and time.time() - hit[0] < 60:
        return hit[1]
    try:
        import modal
        from modal.exception import NotFoundError
    except ImportError:
        return "unknown"
    from opentrain.serve.modal_account import sdk

    try:
        url: str | None = modal.Function.from_name(app_name(base), "serve", **sdk()).get_web_url().rstrip("/")
    except NotFoundError:
        url = None
    except Exception:  # noqa: BLE001 - a network problem is not proof the app is gone
        return "unknown"
    _live[base] = (time.time(), url)
    return url


def _slug(base: str) -> str:
    """The base model as an app-name part. A long name is cut and ends in a short hash of the whole name, so two
    models that share their first 40 characters never get the same server."""
    s = re.sub(r"[^a-z0-9]+", "-", base.lower()).strip("-")
    if len(s) <= 40:
        return s
    import hashlib

    return f"{s[:32].rstrip('-')}-{hashlib.sha256(base.encode()).hexdigest()[:7]}"


def app_name(base: str) -> str:
    """The Modal app that serves ``base``: one per base model in a Modal account and environment."""
    return f"opentrain-serve-{_slug(base)}"


def _retire_containers(base: str, say, *, graceful: bool = True) -> int:
    """Stop the running containers of ``base``'s serving app, so the next request starts the deployment just
    made. ``graceful``: each finishes the requests it is answering first. Returns how many were asked to stop;
    0 when there were none or Modal could not be asked (the wait then notices a server that answers without
    the new model)."""
    from opentrain.serve.gpus import _modal

    app = app_name(base)
    try:
        p = _modal(["container", "list", "--json"], None, 60)
        rows = json.loads(p.stdout or "[]") if p.returncode == 0 else []
    except (OSError, subprocess.TimeoutExpired, ValueError):
        rows = []
    ids = [r.get("container_id") for r in rows if isinstance(r, dict) and r.get("app_name") == app]
    stopped = 0
    for cid in filter(None, ids):
        try:
            q = _modal(["container", "stop", "-y", cid, *(["--graceful"] if graceful else [])], None, 60)
        except (OSError, subprocess.TimeoutExpired):
            continue
        stopped += q.returncode == 0
    if stopped:
        say(f"stopped {stopped} container(s) of the previous {base} server, so the next request starts the new one "
            "(a cold start, a few minutes)")
    return stopped


def _deploying(base: str):
    """Held while ``base``'s server is deployed: one deploy of a base at a time, across threads and servers."""
    from opentrain.serve.gpus import locked

    return locked(_deployments_path().with_name(f"deploy-{_slug(base)}"))


def _plan_serving(base: str, adapter: str | None, rank: int, gpu: str | list[str] | None):
    """What ``endpoint`` must do for ``base`` (called holding the deployments file): ``(cur, want, gpus,
    signature, need)``, ``need`` being "" (the server stands), "new", "outdated" or "moving". Raises
    ServerStopped for a server someone stopped."""
    d = _deployments()
    cur = d.get(base) or {}
    if cur.get("stopped"):
        when = time.strftime("%H:%M", time.localtime(cur["stopped"]))
        raise ServerStopped(
            f"the {base} server on Modal was stopped at {when} ({cur.get('stopped_how') or 'on request'}). "
            "Nothing deploys it again on its own, so it cannot start billing behind the person's back. To use "
            "it, ask the person first, then call serving_start (it bills while a container is up).")
    if cur.get("url") and _live_url(base) not in (cur["url"], "unknown"):
        # the remembered server is gone from the Modal account in use: someone stopped it (the dashboard,
        # `modal app stop`), or the account changed. Either way, never bring it back silently.
        raise ServerStopped(
            f"the {base} server is no longer deployed in this Modal account (stopped from the Modal dashboard "
            "or CLI, or another Modal account is in use now). Nothing deploys it again on its own. To use it, "
            "ask the person first, then call serving_start (it bills while a container is up).")
    want = dict(cur.get("adapters") or {})
    if adapter:
        if int(rank) > RUNTIME_MAX_RANK:
            raise ModalError(f"adapter {adapter} has rank {rank}; the server loads adapters up to rank "
                             f"{RUNTIME_MAX_RANK}. Train at rank {RUNTIME_MAX_RANK} or lower.")
        want[adapter] = rank  # recorded only: the server loads it by name, no redeploy
    if cur.get("url") and cur.get("gpu") and (not gpu or gpu == cur["gpu"]):
        gpus = cur["gpu"]  # the server stands on what was asked: it is not checked again, nor moved
    else:  # a server about to start (asked now, else where it last ran): serve_gpu checks they hold it
        gpus = serve_gpu(base, gpu or cur.get("gpu"))
    moving = bool(cur.get("url") and cur.get("gpu") and gpus != cur["gpu"])
    # A server built from other settings (another vLLM, flags or idle window; or one deployed before adapters
    # loaded at runtime) is replaced, its old containers stopped.
    signature = serve_signature(base, gpus)
    outdated = bool(cur.get("url")) and (not cur.get("runtime_adapters") or cur.get("signature") != signature)
    need = "moving" if moving else "outdated" if outdated else "" if cur.get("url") else "new"
    return cur, want, gpus, signature, need


def endpoint(base: str, adapter: str | None = None, rank: int = 32, gpu: str | list[str] | None = None) -> Endpoint:
    """The endpoint answering for ``base`` (``adapter=None``) or for one adapter on it, deploying
    or redeploying its app first when needed. ``gpu``: the GPU(s) the project wants it served on
    (``serve_gpu(base, trainfile.serve_gpus)``); a server on other GPUs is redeployed onto them. None: no
    preference, so a deployed server keeps its GPU and a new one goes on the GPUs that hold it, highest published peak first."""
    serving_key()
    # One deploy of a base at a time (across threads and servers), but the deployments file is held only to read
    # and to write: a deploy takes up to 30 minutes, and a stop must be able to record itself meanwhile.
    with _deploying(base):
        with _state():
            cur, want, gpus, signature, need = _plan_serving(base, adapter, rank, gpu)
            if not need:
                d = _deployments()
                if want != (cur.get("adapters") or {}):
                    d[base] = {**cur, "adapters": want}
                    _save_deployments(d)
                    cur = d[base]
                _gpu_of[base] = cur.get("gpu") or gpus
        if need:
            from opentrain.kernel.progress import say

            if need == "moving":
                say(f"moving the {base} server from {' or '.join(cur['gpu'])} to {' or '.join(gpus)}: it restarts")
            elif need == "outdated":
                say(f"the {base} server was built from other settings: it is replaced (a cold start)")
            redeploy = bool(cur.get("url"))
            url = deploy(base, want, gpus)
            if redeploy:
                # A container of the previous deployment that is still warm keeps answering, and every request
                # (the readiness check's too) keeps it warm: on 2026-12-10 the base-only server answered
                # "is v1 there?" for 25 minutes and the deployment with v1 never started.
                _retire_containers(base, say)
            with _state():
                d = _deployments()
                now = d.get(base) or {}
                if now.get("stopped"):  # stopped while it deployed: what was just deployed must not stay up
                    stop_app(app_name(base))
                    raise ServerStopped(f"the {base} server on Modal was stopped while it was being deployed "
                                        f"({now.get('stopped_how') or 'on request'}); the new deployment was stopped "
                                        "too. To use it, ask the person first, then call serving_start.")
                _ready_drop(base)
                _live[base] = (time.time(), url)
                want = {**(now.get("adapters") or {}), **want}  # adapters another server added meanwhile stay
                d[base] = {"url": url, "adapters": want, "gpu": gpus, "deployed": time.time(),
                           "runtime_adapters": True, "signature": signature,
                           **({"users": now["users"]} if now.get("users") else {})}
                _save_deployments(d)
                cur = d[base]
                _gpu_of[base] = cur.get("gpu") or gpus
    from opentrain.kernel import settings
    from opentrain.kernel.progress import note_app, note_server
    from opentrain.recipes.models import request_extra

    note_app(app_name(base))  # the job using it carries it, so the server's bill (cold start, idle tail) is its
    idle = int(settings.get("serve_scaledown_seconds"))
    note_server(f"the {base} server on Modal stays up {idle // 60} min {idle % 60} s after its last request, then "
                f"scales to zero (up to ${rate(_gpu_of[base]) * 3600:.2f}/h while up; the setting serve_scaledown_seconds sets the "
                "wait). `opentrain gpus` shows it; `opentrain gpus --stop` stops it now")
    return Endpoint(base_url=cur["url"] + "/v1", model=adapter or "base", api_key_env=KEY_ENV,
                    extra=request_extra(base) or None)


def answering(base: str):
    """Count answers in flight on a Modal endpoint; yields a function giving this answer's cost."""
    return answering_on(_lock, _inflight, lambda s: s * rate(serving_gpu(base)[0]))


_ready: dict[tuple[str, str], float] = {}
STALE_RETIRE_S = 60.0
"""A server answering without the model asked for this long has its containers stopped (once)."""
STALE_GIVE_UP_S = 300.0
"""...and after this long the wait gives up and says why, instead of waiting out a cold start's 25 minutes."""
_waiters: dict[str, int] = {}  # jobs in this process waiting for each base's server to come up


def _stop_after_cancel(base: str, say) -> None:
    """A job was cancelled while its server was still starting. Asking again would only keep a container
    starting, and Modal may still be holding the request that woke it, so stop the app unless something
    else in this process is waiting for it or getting answers from it. Its record is dropped (not marked
    stopped): OpenTrain stopped it, so the next approved job may deploy it again."""
    with _lock:
        shared = _waiters.get(base, 0) > 1 or _inflight["n"] > 0
    if shared:
        say(f"cancelled while waiting for the {base} server; other work here still uses it, so it is left to scale "
            "to zero on its own")
        return
    from opentrain.serve.gpus import modal_stop

    ok, msg = modal_stop(app_name(base))
    if ok:
        with _state():
            d = _deployments()
            if d.pop(base, None) is not None:
                _save_deployments(d)
            _live.pop(base, None)
            _ready_drop(base)
    say(f"cancelled while the {base} server was starting: {msg}" if ok else
        f"cancelled while the {base} server was starting, and stopping it failed ({msg}); `opentrain gpus --stop` "
        "stops it")


STARTUP_CRASH = ("failed during startup", "Runner failed with exception", "Engine core initialization failed",
                 "EngineCore failed", "EngineCore encountered a fatal error", "RuntimeError: Engine core",
                 "CUDA error:", "Fatal Python error", "torch.OutOfMemoryError", "CUDA out of memory",
                 'File "/usr/local/bin/vllm"', "vLLM exited with code")
"""What a server prints when it dies before it serves: Modal's own words when the function dies, and vLLM's when
its engine dies inside a function that stays up (the 2026-12-08 FlashInfer crash looked like a slow cold start
for 25 minutes a request)."""


class ServerLog:
    """The serving app's own log, streamed (``modal app logs -f``) into the job log for as long as a wait
    lasts. Every line is passed on (only progress bars and repeats are dropped), the last lines are kept
    as evidence for an error, and a startup crash reported by Modal is noted for the wait to act on.
    Without ``-f``, ``modal app logs`` prints what is already there and exits: right after a deploy that
    is nothing, so this restarts the stream if it ends while the wait still runs."""

    def __init__(self, app: str, say, since: float | None = None) -> None:
        from collections import deque

        self.app, self.say = app, say
        self.since = since  # lines stamped earlier are the app's history (``logs -f`` replays it), not this start
        self.tail: deque[str] = deque(maxlen=40)
        self._said: deque[str] = deque(maxlen=80)
        self.crash: str | None = None
        self._stop = threading.Event()
        self._proc: subprocess.Popen[str] | None = None

    def start(self) -> ServerLog:
        from opentrain.kernel.progress import carry

        threading.Thread(target=carry(self._run), daemon=True).start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._proc and self._proc.poll() is None:
            self._proc.kill()

    def _run(self) -> None:
        if not _modal_installed():
            self.say(f"cannot show the server's log: the Python OpenTrain runs on ({sys.executable}) has no `modal` "
                     "package, so Modal's own state and bills cannot be read either. Install it there "
                     "(pip install modal) and restart the server.")
            return
        from opentrain.serve.modal_account import cli_env

        while not self._stop.is_set():
            try:
                self._proc = subprocess.Popen([sys.executable, "-u", "-m", "modal", "app", "logs", "-f", "--timestamps",
                                               self.app],
                                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                              env=cli_env({**os.environ, "PYTHONUNBUFFERED": "1"}))
            except OSError as exc:
                self.say(f"cannot read the server's log ({exc}); waiting without it")
                return
            for line in self._proc.stdout or []:
                self.line(line)
            self._proc.wait()
            self._stop.wait(5)  # the stream ended (the app was not up yet, or a blip): follow it again

    def line(self, raw: str) -> None:
        line = raw.rstrip()
        if not line.strip() or "%|" in line:  # blank, or a download/loading progress bar
            return
        stamp, line = _stamped(line)
        if stamp is not None and self.since is not None and stamp < self.since - 5:
            return  # an earlier start's line, replayed: shown as news it says the server is up when it is not
        if not line.strip():
            return
        self.tail.append(line)
        if self.crash is None and any(sign in line for sign in STARTUP_CRASH):
            self.crash = line.strip()
        if line in self._said:  # Modal prints a startup traceback several times over
            return
        self._said.append(line)
        self.say("server: " + line[-300:])

    def evidence(self, n: int = 25) -> str:
        return "\n".join(list(self.tail)[-n:])


def _modal_installed() -> bool:
    import importlib.util

    return importlib.util.find_spec("modal") is not None


def _stamped(line: str) -> tuple[float | None, str]:
    """``modal app logs --timestamps`` puts an ISO time in front of each line: (that time, the rest)."""
    from datetime import datetime

    m = re.match(r"(\d{4}-\d\d-\d\d[ T]\d\d:\d\d:\d\d(?:\.\d+)?(?:[+-]\d\d:?\d\d|Z)?)\s?(.*)$", line)
    if not m:
        return None, line
    try:
        return datetime.fromisoformat(m.group(1).replace("Z", "+00:00")).timestamp(), m.group(2)
    except ValueError:
        return None, line


def wait_ready(ep: Endpoint, timeout: float | None = None) -> None:
    """Block until a scaled-to-zero endpoint answers ``/models`` (cold start), or raise. Skipped for
    an endpoint seen ready in the last minute (it scales down after minutes of idle, not seconds).
    While it waits, the server's own log streams into the job log; a startup crash ends the wait at once,
    with the server's last lines in the error."""
    import urllib.request

    from opentrain.kernel.progress import say

    if time.time() - _ready.get((ep.base_url, ep.model), 0) < 60:
        return
    if timeout is None:
        from opentrain.kernel import settings

        timeout = float(settings.get("serve_wait_seconds"))
    start = time.time()
    t_end = start + timeout
    base = next((b for b, d in _deployments().items() if ep.base_url.startswith(d.get("url") or "\0")), None)
    log = ServerLog(app_name(base), say, since=start).start() if base else None
    if base:
        with _lock:
            _waiters[base] = _waiters.get(base, 0) + 1
    try:
        return _wait(ep, t_end, start, say, urllib.request, log, base=base)
    finally:
        if log:
            log.stop()
        if base:
            with _lock:
                _waiters[base] = max(0, _waiters.get(base, 1) - 1)


def _load_adapter(ep: Endpoint, urllib_request) -> tuple[str, str]:
    """Ask the server for one token from adapter ``ep.model``, which makes vLLM load it from the volume.
    ("ready", ""), ("missing", why): not found (yet) where this container looks, or ("broken", why): found but
    vLLM refused it (a wrong base model, a rank above the server's limit, modules it cannot serve)."""
    from opentrain import USER_AGENT

    body = json.dumps({"model": ep.model, "prompt": "ok", "max_tokens": 1}).encode()
    req = urllib_request.Request(f"{ep.base_url}/completions", data=body, method="POST",
                                 headers={"Authorization": f"Bearer {serving_key()}", "User-Agent": USER_AGENT,
                                          "Content-Type": "application/json"})
    try:
        with urllib_request.urlopen(req, timeout=120) as r:  # noqa: S310 - our own server
            r.read()
        return "ready", ""
    except Exception as exc:  # noqa: BLE001 - HTTP errors carry vLLM's reason in their body
        code = getattr(exc, "code", None)
        try:
            detail = exc.read().decode()[:300] if hasattr(exc, "read") else str(exc)
        except Exception:  # noqa: BLE001
            detail = str(exc)
        if code == 400:
            return "broken", detail
        return "missing", f"{ep.model}: HTTP {code or '-'} {detail[:200]}"


def _wait(ep: Endpoint, t_end: float, start: float, say, urllib_request, log: ServerLog | None = None, *,
          base: str | None = None) -> None:
    from opentrain.kernel.progress import cancelled, check

    last, said = "", 0.0
    stale_since: float | None = None  # when the server first answered without ``ep.model``
    retired = False
    while time.time() < t_end:
        if cancelled():  # stop asking: every request keeps the GPU starting or awake
            say(f"cancelled while waiting for the model ({int(time.time() - start)}s)")
            if base:
                _stop_after_cancel(base, say)
            check()
        if log and log.crash:  # asking again only starts another container that runs the same code
            raise ModalError(f"{ep.base_url}: the server's last lines:\n{log.evidence()}\n"
                             f"The model server crashed while starting ({log.crash}), after "
                             f"{int(time.time() - start)}s. Modal restarts it, but each start runs the same code "
                             "and fails the same way; the traceback above names the file and line.") from None
        if time.time() - said >= 30:
            said = time.time()
            say(f"waiting for the model to answer ({int(time.time() - start)}s so far)")
        from opentrain import USER_AGENT

        req = urllib_request.Request(f"{ep.base_url}/models", headers={"Authorization": f"Bearer {serving_key()}",
                                                                       "User-Agent": USER_AGENT})
        try:
            with urllib_request.urlopen(req, timeout=30) as r:  # noqa: S310 - short, so a cancel lands soon
                names = [m["id"] for m in json.loads(r.read().decode()).get("data", [])]
                if ep.model in names:
                    _ready[(ep.base_url, ep.model)] = time.time()
                    say(f"model ready after {int(time.time() - start)}s")
                    return
                last = f"{ep.model} not among {names}"
                if ep.model != "base" and "base" in names:
                    # The base is up; an adapter loads on its first request. Ask for one token to load it now.
                    state, why = _load_adapter(ep, urllib_request)
                    if state == "ready":
                        _ready[(ep.base_url, ep.model)] = time.time()
                        say(f"model ready after {int(time.time() - start)}s ({ep.model} loaded on the server)")
                        return
                    if state == "broken":
                        raise ModalError(f"the {ep.model} adapter is on the server's volume but vLLM could not load "
                                         f"it: {why}") from None
                    last = why
                # Up and answering, but the model is not there: the adapter is not on the volume this container
                # sees yet, or a container of an older deployment is answering. It stays warm as long as it is
                # asked, so waiting longer never helps.
                stale_since = stale_since or time.time()
                if base and not retired and time.time() - stale_since >= STALE_RETIRE_S:
                    retired = True
                    _retire_containers(base, say, graceful=False)
                if time.time() - stale_since >= STALE_GIVE_UP_S:
                    raise ModalError(
                        f"{ep.base_url} is up but cannot serve {ep.model} after {int(time.time() - stale_since)}s "
                        f"({last}){' even after its containers were stopped' if retired else ''}. Either the adapter "
                        f"is not at /vol/adapters/{ep.model} on the opentrain volume, or a container of an older "
                        "deployment is answering. `opentrain gpus --stop` stops the server; the next approved job "
                        "deploys it again.") from None
        except ModalError:
            raise
        except Exception as exc:  # noqa: BLE001 - cold starts surface as several error types
            last = str(exc)
            code = getattr(exc, "code", None)
            if code in (401, 403, 404) and time.time() - start > 90:
                # a cold start answers late, never "not found" or "refused" for minutes: the address is wrong
                # (the app is gone or belongs to another account). Say so now rather than wait out the clock.
                _live.pop(next((b for b, d in _deployments().items() if ep.base_url.startswith(d.get("url") or "\0")), ""), None)
                raise ModalError(f"{ep.base_url} answers HTTP {code} ({last[:120]}): the server there is gone or "
                                 "not this account's. Starting the job again deploys it in the Modal account in use.") from None
        for _ in range(5):  # sleep in small steps so a cancel lands within a second
            if cancelled() or (log and log.crash):
                break
            time.sleep(1)
    tail = log.evidence() if log and log.tail else "(nothing: the server printed no log lines)"
    if log and log.crash:
        raise ModalError(f"{ep.base_url}: the server crashed while starting; its last lines:\n{tail}")
    raise ModalError(f"{ep.base_url}: the server's last lines:\n{tail}\n"
                     f"{ep.base_url} did not come up: {last}")


# ------------------------------------------------------------------ batched evals


EVAL_TOKENS_PER_S = 3000
"""Batched answer tokens per second on an L40S for a model up to 2B: a rule of thumb, as are the two below."""
EVAL_ANSWER_SHARE = 0.6
"""The share of ``max_tokens`` an answer is taken to use (most stop well before it): a guess."""
EVAL_LOAD_S = 420
"""Seconds to load the model into vLLM once the container is up (the container's own start is
``hardware.STARTUP_MIN``, counted once): a guess."""


def eval_options(base: str, rows: int, max_tokens: int, gpus: list[str] | None = None) -> list[dict[str, Any]]:
    """For a batched eval: each GPU that serves ``base`` (or ``gpus``, the chat's ``serve gpu``) with estimated
    minutes and dollars (a cold start and the answers at ``EVAL_TOKENS_PER_S``, most stopping well before
    ``max_tokens``), in ``hardware.options``' order."""
    from opentrain.recipes import hardware
    from opentrain.recipes.models import serve_context

    # checked against its size at the context the batch loads it with: a choice that cannot hold it is left out
    held = serve_gpu(base, gpus, ctx=serve_context(base))
    p = max(hardware.model_memory(base)["params_b"], 0.5)
    seconds = rows * max_tokens * EVAL_ANSWER_SHARE / (EVAL_TOKENS_PER_S / max(1.0, p / 2))  # slower past 2B
    opts = hardware.options(held, seconds, rate=rate, setup_s=EVAL_LOAD_S,
                            basis="the batched-answer rule of thumb (EVAL_TOKENS_PER_S, EVAL_ANSWER_SHARE)")
    return opts if not gpus else sorted(opts, key=lambda o: gpus.index(o["gpu"]))  # a choice keeps its order


def eval_gpus(base: str, rows: int | None = None, max_tokens: int | None = None,
              gpus: list[str] | None = None) -> list[str]:
    """GPUs for a batched eval, in the order Modal tries them: ``gpus`` when chosen (the chat's ``serve gpu``),
    else the ones that serve ``base`` in ``eval_options``' order when its size is known."""
    if gpus:
        from opentrain.recipes.models import serve_context

        return serve_gpu(base, gpus, ctx=serve_context(base))  # the context the batch loads it with
    if rows and max_tokens:
        return [o["gpu"] for o in eval_options(base, rows, max_tokens)]
    from opentrain.recipes.models import serve_context

    return serve_gpu(base, ctx=serve_context(base))


def eval_estimate(base: str, rows: int, max_tokens: int, gpus: list[str] | None = None) -> float:
    """Dollars a batched eval may cost, counted while it runs: the estimate on the GPU it starts on
    (``eval_options``' first, or the first chosen)."""
    return eval_options(base, rows, max_tokens, gpus)[0]["usd"]


def batch_generate(spec: dict[str, Any], conversations: list[list[dict[str, str]]], *, timeout_s: int):
    """Run ``opentrain_modal.generate`` in an ephemeral app and yield its events (``batch_gen.run``'s), after
    an ``app`` event naming the app, so the caller can stop it (``stop_app``) if it stops answering. Leaving
    the generator stops the app."""
    if missing_modules("modal"):
        raise ModalError("missing modal: pip install 'opentrain-cli[modal]'")
    ok, why = configured()
    if not ok:
        raise ModalError(f"Modal is not set up: {why}")
    from opentrain.serve.gpus import forget, remember
    from opentrain.serve.modal_account import sdk

    gpus = eval_gpus(spec["base"], len(conversations), int(spec.get("max_tokens") or 2048), spec.get("gpus"))
    if gpu_count(gpus) > 1:  # loaded as the server would be: split over the GPUs it needs
        spec = {**spec, "tensor_parallel": gpu_count(gpus)}
    limit = min(24 * 3600, -(-int(timeout_s) // 1800) * 1800)  # whole half hours: the image carries it, keep few
    mod = load_app(OT_MODAL_MODE="eval", OT_EVAL_GPU=json.dumps(gpus), OT_EVAL_TIMEOUT_S=str(limit))
    with mod.app.run(**sdk()):
        app_id = mod.app.app_id
        remember("modal", "eval", app_id, name="opentrain-eval", usd_per_hour=round(rate(gpus) * 3600, 2))
        try:
            yield {"event": "app", "app_id": app_id, "gpus": gpus}
            yield from mod.generate.remote_gen(spec, conversations)
        finally:
            forget(app_id)


def average_adapters(jobs: list[str], name: str) -> dict[str, Any]:
    """Average finished jobs' adapters into ``adapters/<name>`` on the volume, on a CPU container (cents at most):
    ``{rank, lost, layers}`` (``adapter_average.average``)."""
    if missing_modules("modal"):
        raise ModalError("missing modal: pip install 'opentrain-cli[modal]'")
    ok, why = configured()
    if not ok:
        raise ModalError(f"Modal is not set up: {why}")
    from opentrain.serve.modal_account import sdk

    mod = load_app(OT_MODAL_MODE="train")
    with mod.app.run(**sdk()):
        return mod.average_adapters.remote(jobs, name, RUNTIME_MAX_RANK)


def volume_file(path: str) -> bytes | None:
    """A file on the ``opentrain`` volume (``adapters/x/adapter_config.json``), or None when it is not there."""
    import modal

    from opentrain.serve.modal_account import sdk

    try:
        return b"".join(modal.Volume.from_name("opentrain", **sdk()).read_file(path.lstrip("/")))
    except Exception as exc:  # noqa: BLE001 - the SDK raises several types for a missing file
        if "not found" in str(exc).lower() or "no such" in str(exc).lower() or type(exc).__name__ == "NotFoundError":
            return None
        raise ModalError(f"could not read {path} on the opentrain volume: {exc}") from None


def volume_files(folder: str) -> dict[str, int]:
    """The files at the top level of a folder on the ``opentrain`` volume: name to bytes."""
    import modal
    from modal.volume import FileEntryType

    from opentrain.serve.modal_account import sdk

    try:
        return {str(e.path).rsplit("/", 1)[-1]: int(e.size or 0)
                for e in modal.Volume.from_name("opentrain", **sdk()).listdir(folder) if e.type == FileEntryType.FILE}
    except Exception as exc:  # noqa: BLE001 - the SDK raises several types
        raise ModalError(f"could not list {folder} on the opentrain volume: {exc}") from None


if __name__ == "__main__":
    raise SystemExit(worker_main(sys.argv[1:], run))
