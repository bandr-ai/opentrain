"""Local training on Apple silicon with Unsloth's MLX trainers (``unsloth_zoo.mlx``), in a detached worker:
SFT, RL (GRPO) and rejection sampling.

Unsloth's Python package dispatches to MLX on a Mac (``unsloth.DEVICE_TYPE == "mlx"``); its own Mac CI installs
``unsloth_zoo`` from git (the PyPI release has no MLX trainer) plus a CPU torch, which ``train_on_responses_only``
imports. The worker runs in that environment through ``uv run`` and reads OpenTrain's own modules from a folder
holding only the ``opentrain`` package, so none of this project's other packages mix into it.

The methods, with the settings every other trainer reads (``algorithm.settings``):

* ``sft``: ``MLXTrainer`` with the loss on the answers (``train_on_responses_only``, markers from the template).
* ``rl``: ``MLXGRPOTrainer`` configured as the Modal Unsloth runner configures TRL's (``trl_run.grpo_parts``):
  ``samples`` per prompt, ``prompts_per_step`` groups per optimizer step, Dr. GRPO advantages (no std scaling),
  token-mean loss, no KL term; the reward is the dataset's grader on the final answer, shaped by
  ``length_penalty``, as ``common.reward`` scores it.
* ``rejection``: each round, ``samples`` answers per prompt from the current weights (Unsloth's batched sampler),
  a cut-off answer scored 0, at most ``keep`` distinct passing answers kept per prompt (the shortest first with
  ``prefer: shortest``), and an SFT pass on those, as ``algorithm.rejection`` does.

A python grader runs in a sandboxed child process here (``grader_fn(inprocess=False)``), as on every trainer that
runs on the person's machine.

API relied on (unsloth-zoo main at ``ZOO``, read 2026-12-21): ``FastMLXModel.from_pretrained/get_peft_model``,
``MLXTrainer``/``MLXTrainingConfig``, ``MLXGRPOTrainer``/``MLXGRPOConfig``, ``train_on_responses_only``,
``generate.generate_batch``, ``save_pretrained_merged(save_method="lora")`` and ``peft_interop.export_peft_adapter``
(PEFT names, so ``opentrain model run`` reads the adapter as it reads a Modal one).

Run on an M5 Pro (24 GB), 2026-12-21: rejection sampling and GRPO on Qwen3.5-0.8B through this worker, then
served with ``opentrain model run``; SFT on Qwen3.5-0.8B (200 rows, 50 steps) in 23 s and on Qwen3.5-4B in 98 s.
"""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

ZOO = "7753bffee9f853845a06b30fc1b99a635d2d6511"
DEPS = (f"unsloth_zoo @ git+https://github.com/unslothai/unsloth-zoo@{ZOO}", "torch==2.10.0",
        "aiohttp>=3.10")  # the grader sandbox reads the server's paths (``kernel.sandbox``)
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
METHODS = ("sft", "rl", "rejection")


def launcher() -> tuple[list[str], dict[str, str]]:
    """The interpreter prefix and environment the worker runs with, or RuntimeError saying what is missing."""
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("Unsloth on a Mac trains in its own environment, which needs uv "
                           "(https://docs.astral.sh/uv/); install it, or train on the own loop (framework own)")
    import opentrain

    pkg = Path(opentrain.__file__).resolve().parent
    root = Path(tempfile.gettempdir()) / f"opentrain-src-{os.getuid()}"
    root.mkdir(exist_ok=True)
    link = root / "opentrain"
    if not (link.is_symlink() and link.resolve() == pkg):
        tmp = root / f"opentrain.{os.getpid()}"
        tmp.unlink(missing_ok=True)
        tmp.symlink_to(pkg)
        tmp.replace(link)
    prefix = [uv, "run", "--quiet", "--no-project", "--python", "3.12", *(a for d in DEPS for a in ("--with", d)),
              "python"]
    return prefix, {"PYTHONPATH": str(root)}


# ---------------------------------------------------------------- inside the worker (the MLX environment)


def _loose_modules() -> None:
    """``common``, ``trl_run``, ``algorithm``, ``gpu_train`` and ``graders`` as the GPU runners import them."""
    from opentrain.recipes.frameworks.remote import BACKENDS, RUNNERS

    for p in (str(RUNNERS), str(BACKENDS)):
        if p not in sys.path:
            sys.path.append(p)


def _score(spec: dict[str, Any]):
    """``(prompt text, answer, reference, tokens) -> reward``: ``common.reward`` with the grader sandboxed."""
    import algorithm
    import gpu_train

    s = algorithm.settings(spec)
    grade = gpu_train.grader_fn(s.get("grader"), inprocess=False)
    if grade is None:
        raise ValueError("this method needs a grader that runs here (exact, contains, regex, number or python); "
                         "a judge or command grader cannot score samples on this machine")

    def score(text: str, answer: str, reference: str, tokens: int) -> float:
        return algorithm.shaped(float(grade(text, algorithm.final_answer(answer), reference)), tokens, s)

    return score, grade


def _load(spec: Any):
    from unsloth_zoo.mlx.loader import FastMLXModel

    model, tok = FastMLXModel.from_pretrained(spec.base_model, load_in_4bit=bool(spec.extra.get("load_in_4bit")),
                                              dtype="bfloat16", text_only=True, max_seq_length=spec.max_tokens)
    model = FastMLXModel.get_peft_model(model, r=spec.lora_rank, lora_alpha=2 * spec.lora_rank, lora_dropout=0.0,
                                        target_modules=TARGETS, use_gradient_checkpointing=False,
                                        random_state=int(spec.extra.get("seed", 0)))
    return model, tok


class Cancelled(Exception):
    pass


def _reporter(store: Any, jid: str, total: int, offset: int = 0, trainer: Any = None, **fixed: Any):
    """The trainers' step callback: progress, loss (and reward, for GRPO) into the job file; a cancel stops it."""

    def step(step, steps, loss, lr, tok_s, peak_gb, elapsed, num_tokens, grad_norm=None, **_):
        n = offset + int(step)
        fields: dict[str, Any] = {"progress": round(min(n / max(total, 1), 1.0), 4), "loss": float(loss), **fixed}
        hist = getattr(getattr(trainer, "state", None), "log_history", None) or []
        reward = next((h["reward"] for h in reversed(hist) if isinstance(h, dict) and "reward" in h), None)
        if isinstance(reward, (int, float)):
            fields["reward"] = float(reward)
        store.update(jid, detail=f"step {n}/{total} on mlx ({tok_s:.0f} tok/s, {peak_gb:.1f} GB)", **fields)
        store.log(jid, f"step {n}/{total} loss {float(loss):.4f}"
                       + (f" reward {fields['reward']:.3f}" if "reward" in fields else "")
                       + f" lr {lr:.2e} tok/s {tok_s:.0f} peak {peak_gb:.2f} GB")
        if store.cancel_requested(jid):
            raise Cancelled()

    return step


def _sft_trainer(model, tok, rows: list[dict[str, Any]], spec: Any, out: Path, epochs: float, lr: float,
                 max_steps: int = -1):
    from unsloth_zoo.mlx.trainer import MLXTrainer, MLXTrainingConfig, train_on_responses_only

    want = spec.extra.get("device_batch")
    micro = int(want) if isinstance(want, int) and want > 0 else min(spec.batch_size, 4)
    cfg = MLXTrainingConfig(per_device_train_batch_size=micro,
                            gradient_accumulation_steps=max(1, spec.batch_size // micro),
                            num_train_epochs=epochs, max_steps=max_steps, learning_rate=lr,
                            lr_scheduler_type="linear", warmup_steps=0, optim="adamw", logging_steps=1,
                            max_seq_length=spec.max_tokens, output_dir=str(out / "trainer"), save_steps=0,
                            eval_steps=0, seed=int(spec.extra.get("seed", 0)))
    trainer = MLXTrainer(model=model, tokenizer=tok, train_dataset=rows, args=cfg)
    if spec.extra.get("assistant_only_loss", True):
        trainer = train_on_responses_only(trainer)  # markers read from the model's own template
    return trainer


def _rows(spec: Any) -> list[dict[str, Any]]:
    from opentrain.recipes.backends.modal_backend import template_rows
    from opentrain.recipes.backends.tinker import hf_messages, read_examples

    return template_rows(spec, [{"messages": hf_messages(r["messages"]), **({"tools": r["tools"]} if r.get("tools")
                                                                             else {})}
                                for r in read_examples(spec.data)])


def _sft(store, jid, spec, model, tok, out) -> None:
    rows = _rows(spec)
    total = int(spec.extra.get("max_steps") or 0) or math.ceil(len(rows) / spec.batch_size) * spec.epochs
    trainer = _sft_trainer(model, tok, rows, spec, out, spec.epochs, spec.learning_rate,
                           int(spec.extra.get("max_steps") or -1))
    trainer.add_step_callback(_reporter(store, jid, total))
    trainer.train()


def _rl(store, jid, spec, model, tok, out) -> dict[str, Any]:
    import algorithm
    import common
    import trl_run
    from unsloth_zoo.mlx.trainer import MLXGRPOConfig, MLXGRPOTrainer

    from opentrain.recipes.backends import spec_to_dict

    sd = spec_to_dict(spec)
    s = algorithm.settings(sd)
    rows = _rows(spec)
    # rendered here with the run's thinking switch: Unsloth's GRPO under trl 1.18 drops per-row template arguments
    kw = common.template_kwargs(rows)
    text_tok = getattr(tok, "tokenizer", tok)
    items = [{**x, "prompt": text_tok.apply_chat_template(x["prompt"], tokenize=False, add_generation_prompt=True,
                                                          **kw)}
             for x in common.prompts(rows)]
    k, per_step, steps = int(s["samples"]), int(s["prompts_per_step"]), int(s["steps"])
    cfg = MLXGRPOConfig(max_steps=steps, num_generations=k, per_device_train_batch_size=k,
                        gradient_accumulation_steps=per_step, max_completion_length=int(s["max_new_tokens"]),
                        max_prompt_length=max(64, spec.max_tokens - int(s["max_new_tokens"])),
                        temperature=float(s["temperature"]), top_p=1.0, scale_rewards="none", loss_type="dapo",
                        beta=0.0, learning_rate=spec.learning_rate, lr_scheduler_type="linear", warmup_steps=0,
                        optim="adamw", logging_steps=1, max_seq_length=spec.max_tokens,
                        output_dir=str(out / "trainer"), save_steps=0, eval_steps=0,
                        seed=int(s.get("seed", 0)))
    score, _ = _score(sd)
    trainer = MLXGRPOTrainer(model=model, tokenizer=tok, train_dataset=items, args=cfg,
                             reward_funcs=[trl_run.grpo_reward(score)])
    trainer.add_step_callback(_reporter(store, jid, steps, trainer=trainer))
    trainer.train()
    hist = [h for h in getattr(trainer.state, "log_history", []) if isinstance(h, dict) and "reward" in h]
    rewards = [round(float(h["reward"]), 4) for h in hist]
    if rewards:  # a step's reward is logged after its callback, so the last one is set here
        store.update(jid, reward=rewards[-1])
    return {"method": "rl", "steps": steps, "rewards": rewards}


def _sample(model, tok, prompts: list[str], k: int, temperature: float, max_new: int, seed: int):
    """``k`` completions per rendered prompt: ``[[(text, cut off)] * k] * len(prompts)``."""
    from unsloth_zoo.mlx.generate import GenerationDefaults, GenerationRequest, SamplingParams, generate_batch

    reqs = [GenerationRequest(prompt=p, sampling=SamplingParams(temperature=temperature, top_p=1.0,
                                                                seed=seed + i * k + j), logprobs=False)
            for i, p in enumerate(prompts) for j in range(k)]
    res = generate_batch(model, getattr(tok, "tokenizer", tok), reqs,
                         defaults=GenerationDefaults(max_tokens=max_new, completion_batch_size=min(32, len(reqs))))
    flat = [(r.text, r.finish_reason == "length") for r in res]
    return [flat[i * k:(i + 1) * k] for i in range(len(prompts))]


def _rejection(store, jid, spec, model, tok, out) -> dict[str, Any]:
    import algorithm
    import common

    from opentrain.recipes.backends import spec_to_dict

    sd = spec_to_dict(spec)
    s = algorithm.settings(sd)
    rows = _rows(spec)
    kw = common.template_kwargs(rows)
    items = common.prompts(rows)
    rounds, k, keep, max_new = int(s["rounds"]), int(s["samples"]), int(s["keep"]), int(s["max_new_tokens"])
    _, grade = _score(sd)
    text_tok = getattr(tok, "tokenizer", tok)
    rendered = [text_tok.apply_chat_template(x["prompt"], tokenize=False, add_generation_prompt=True, **kw)
                for x in items]
    rng = random.Random(int(s.get("seed", 0)))
    est = rounds * math.ceil(len(items) * min(k, keep) / spec.batch_size)
    done, history = 0, []
    for rnd in range(rounds):
        if store.cancel_requested(jid):
            raise Cancelled()
        store.update(jid, detail=f"round {rnd + 1}/{rounds}: sampling {k} answers for each of {len(items)} prompts")
        kept, solved, scores, cut = [], 0, [], 0
        for i in range(0, len(items), 16):
            groups = _sample(model, tok, rendered[i:i + 16], k, float(s["temperature"]), max_new,
                             int(s.get("seed", 0)) * 1_000_003 + rnd * 10_007 + i * k)
            for x, group in zip(items[i:i + 16], groups):
                seen, good = set(), []
                for answer, unfinished in group:
                    cut += unfinished
                    g = 0.0 if unfinished else float(grade(x["text"], algorithm.final_answer(answer), x["reference"]))
                    scores.append(g)
                    if g >= 1.0 and answer.strip() not in seen:
                        seen.add(answer.strip())
                        good.append(answer)
                solved += bool(good)
                if s.get("prefer") == "shortest":
                    good.sort(key=len)
                kept += [{"messages": [*x["prompt"], {"role": "assistant", "content": a}],
                          **({"chat_template_kwargs": kw} if kw else {})} for a in good[:keep]]
            if store.cancel_requested(jid):
                raise Cancelled()
        rate = sum(scores) / max(1, len(scores))
        history.append({"round": rnd + 1, "sample_accuracy": round(rate, 4), "prompts_solved": solved,
                        "kept": len(kept), "cut_off": round(cut / max(1, len(scores)), 4)})
        store.log(jid, f"round {rnd + 1}: {rate:.1%} of samples correct, {solved}/{len(items)} prompts solved, "
                       f"training on {len(kept)} answers" + (f"; {cut} cut off at {max_new} tokens" if cut else ""))
        store.update(jid, reward=round(rate, 4), metrics={"sample_accuracy": round(rate, 4),
                                                          "prompts_solved": solved, "kept": len(kept)})
        if not kept:
            continue
        rng.shuffle(kept)
        trainer = _sft_trainer(model, tok, kept, spec, out, 1, spec.learning_rate)
        trainer.add_step_callback(_reporter(store, jid, max(est, done + 1), offset=done, round=rnd + 1))
        trainer.train()
        done += math.ceil(len(kept) / spec.batch_size)
    if not done:
        raise RuntimeError("no sampled answer was correct in any round: the base model cannot solve these prompts "
                           "yet; train with sft first")
    return {"method": "rejection", "steps": done, "rounds": history}


def _save(store, jid, spec, model, tok, out) -> Path:
    from huggingface_hub import hf_hub_download
    from unsloth_zoo.mlx.peft_interop import export_peft_adapter

    native = out / "mlx-adapter"
    model.save_pretrained_merged(str(native), tok, save_method="lora")
    base = Path(spec.base_model)
    cfg_path = base / "config.json" if base.is_dir() else Path(hf_hub_download(spec.base_model, "config.json"))
    adapter = out / "adapter"
    if adapter.exists():
        shutil.rmtree(adapter)
    export_peft_adapter(str(native), str(adapter), base_config=json.loads(cfg_path.read_text()))
    for name in ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json"):
        if (native / name).is_file():
            shutil.copyfile(native / name, adapter / name)
    store.log(jid, f"adapter saved: {adapter} (PEFT; MLX original at {native})")
    return adapter


def run(store: Any, job: dict[str, Any]) -> None:
    from opentrain.recipes.backends import spec_from_dict

    _loose_modules()
    jid = job["job_id"]
    spec = spec_from_dict(job["spec"])
    if spec.method not in METHODS:
        raise ValueError(f"{spec.method} does not run on this Mac; it runs {', '.join(METHODS)}")
    out = Path(job["output_dir"])
    store.log(jid, f"Unsloth MLX (unsloth_zoo {ZOO[:7]}): {spec.method} on {spec.base_model}, LoRA rank "
                   f"{spec.lora_rank}")
    store.update(jid, detail="loading the model with Unsloth (MLX)")
    model, tok = _load(spec)
    summary: dict[str, Any] = {}
    try:
        if spec.method == "sft":
            _sft(store, jid, spec, model, tok, out)
        elif spec.method == "rl":
            summary = _rl(store, jid, spec, model, tok, out)
        else:
            summary = _rejection(store, jid, spec, model, tok, out)
    except Cancelled:
        store.log(jid, "cancelled")
        store.update(jid, state="cancelled", detail="cancelled; no adapter saved")
        return
    adapter = _save(store, jid, spec, model, tok, out)
    said = "trained with unsloth (default, MLX)"
    store.update(jid, state="succeeded", progress=1.0, checkpoint=str(adapter), cost_usd=0.0, trained_with=said,
                 **({"summary": summary} if summary else {}),
                 detail=f"done on mlx; adapter at {adapter} · {said}")


if __name__ == "__main__":
    from opentrain.recipes.backends import worker_main

    raise SystemExit(worker_main(sys.argv[1:], run))
