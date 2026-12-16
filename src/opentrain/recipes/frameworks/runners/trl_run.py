"""TRL on the GPU (trl 1.19.0): SFT with ``SFTTrainer``, RL with ``GRPOTrainer`` (vLLM colocated), OPD with
``GKDTrainer`` (``lmbda=1``: every batch is the student's own samples; ``beta=1``: reverse KL to the teacher,
token by token, which is what on-policy distillation minimises). See ``frameworks/trl.py``."""

from __future__ import annotations

import math
from typing import Any

import common


def lora(spec: dict[str, Any]):
    from peft import LoraConfig

    r = int(spec["lora_rank"])
    return LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.0, target_modules=common.lora_targets(spec),
                      task_type="CAUSAL_LM")


def reporter(stopped: list[bool]):
    from transformers import TrainerCallback

    last = [None]  # the latest training loss, carried on a validation step so the loss curve is not pulled to 0

    class Report(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kw):
            logs = logs or {}
            if "loss" in logs or "reward" in logs:  # Trainer logs "loss"; GRPO adds "reward", "kl", ...
                last[0] = logs.get("loss", last[0])
                common.step(state.global_step, state.max_steps, logs.get("loss"), reward=logs.get("reward"),
                            kl=logs.get("kl"))
            if "eval_loss" in logs:  # SFT's held-out rows (see ``held_out``): drawn with the training loss
                common.step(state.global_step, state.max_steps, last[0], val_loss=logs["eval_loss"])

        def on_step_end(self, args, state, control, **kw):
            if common.stop_requested() and not stopped[0]:
                stopped[0] = True
                control.should_training_stop = True
                common.log("asked to stop early: saving the adapter")

    return Report()


def common_args(spec: dict[str, Any], s: dict[str, Any]) -> dict[str, Any]:
    extra = spec.get("extra") or {}
    return {"output_dir": "/tmp/trl-out", "learning_rate": float(spec["learning_rate"]), "bf16": True,
            "logging_steps": 1, "save_strategy": "no", "report_to": "none", "seed": int(extra.get("seed", 0)),
            "gradient_checkpointing": True}


def sft_examples(spec: dict[str, Any], rows: list[dict[str, Any]], tokenizer=None) -> list[dict[str, Any]]:
    """What ``SFTTrainer`` trains on. Prompt-answer rows: TRL's conversational prompt-completion pairs (loss on
    the answer). With any agent trace in the set: every row rendered by the model's chat template with its tool
    specs, tool calls and tool results, as ``input_ids`` + ``labels`` (-100 except on assistant tokens), the
    pre-tokenized rows TRL trains on as they are. The tokens are ``gpu_train.trace_tokens``': the masking
    OpenTrain's own SFT uses, so the two loops learn the same thing from a trace, on any chat template (TRL's
    ``assistant_only_loss`` needs ``{% generation %}`` markers that many templates lack)."""
    data = [common.sft_row(r) for r in rows]
    if not any("messages" in x for x in data):
        return data
    import gpu_train

    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(spec["base_model"])
    out = [ex for x in data for ex in gpu_train.trace_tokens(tokenizer, x, int(spec["max_tokens"]))]
    common.log(f"agent traces: {len(data)} rows as {len(out)} tokenized examples, loss on every assistant turn")
    return out


MIN_HELD_OUT = 20
"""Fewer distinct rows than this: nothing is held out (a validation loss on one or two rows is noise, and the
rows are worth more trained on)."""


def held_out(rows: list[dict[str, Any]], fraction: float, seed: int = 0):
    """Rows to train on and rows to measure validation loss on, split by session before windowing (all parts of a
    trace on one side), as the Tinker loop splits (``data/diagnostics.validation_split``)."""
    import hashlib
    import json

    if not 0 <= fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")

    def key(row):
        return (row.get("meta") or {}).get("trace") or hashlib.sha256(
            json.dumps(row.get("messages"), sort_keys=True, default=str).encode()).hexdigest()

    keys = sorted({key(r) for r in rows}, key=lambda k: hashlib.sha256(f"{seed}:{k}".encode()).hexdigest())
    if not fraction or len(keys) < MIN_HELD_OUT:
        return rows, []
    held = set(keys[:max(1, round(len(keys) * fraction))])
    return [r for r in rows if key(r) not in held], [r for r in rows if key(r) in held]


def sft(spec, rows, s):
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    extra = spec.get("extra") or {}
    train, val = held_out(rows, float(extra.get("validation_fraction", .05)), int(extra.get("seed", 0)))
    data = sft_examples(spec, train)
    device = int(extra.get("device_batch", 4))
    evals = {}
    if val:
        common.log(f"validation: {len(val)} of {len(rows)} rows held out; loss on them every "
                   f"{int(extra.get('validation_every', 20))} steps")
        evals = {"eval_strategy": "steps", "eval_steps": max(1, int(extra.get("validation_every", 20))),
                 "per_device_eval_batch_size": device}
    cfg = SFTConfig(num_train_epochs=spec["epochs"], per_device_train_batch_size=device,
                    gradient_accumulation_steps=max(1, int(spec["batch_size"]) // device),
                    lr_scheduler_type="cosine", warmup_steps=0.05, max_length=spec["max_tokens"],
                    **evals, **common_args(spec, s))
    held = {"eval_dataset": Dataset.from_list(sft_examples(spec, val))} if val else {}
    return lambda cb: SFTTrainer(model=spec["base_model"], args=cfg, train_dataset=Dataset.from_list(data),
                                 peft_config=lora(spec), callbacks=[cb], **held)


def grpo_reward(score):
    """TRL's reward signature: one score per completion; dataset columns arrive as keyword lists."""

    def reward(prompts, completions, completion_ids=None, reference=None, text=None, **kw) -> list[float]:
        out = []
        for i, c in enumerate(completions):
            answer = c[-1]["content"] if isinstance(c, list) else str(c)
            tokens = len(completion_ids[i]) if completion_ids is not None else len(answer) // 4
            out.append(score(text[i], answer, reference[i], tokens))
        return out

    reward.__name__ = "opentrain_grader"
    return reward


def grpo(spec, rows, s):
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    items = common.prompts(rows)
    k, per_step = int(s["samples"]), int(s["prompts_per_step"])
    cfg = GRPOConfig(
        max_steps=int(s["steps"]), num_generations=k,
        per_device_train_batch_size=k, gradient_accumulation_steps=per_step,  # one optimizer step: per_step groups
        max_completion_length=int(s["max_new_tokens"]), temperature=float(s["temperature"]),
        use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=float(s.get("vllm_memory", 0.3)),
        scale_rewards="none", loss_type="dapo", beta=0.0,  # Dr. GRPO advantages, token-mean loss, no KL term
        chat_template_kwargs=common.template_kwargs(rows) or None,  # the run's thinking switch
        **common_args(spec, s))
    return lambda cb: GRPOTrainer(model=spec["base_model"], reward_funcs=grpo_reward(common.reward(spec)), args=cfg,
                                  train_dataset=Dataset.from_list(items), peft_config=lora(spec), callbacks=[cb])


def gkd(spec, rows, s):
    from datasets import Dataset
    from trl.experimental.gkd import GKDConfig, GKDTrainer

    if not s.get("teacher"):
        raise ValueError("OPD needs a teacher model (extra.teacher) that shares the student's tokenizer")
    items = common.prompts(rows)
    per_step = int(s["prompts_per_step"])
    cfg = GKDConfig(
        max_steps=int(s["steps"]), per_device_train_batch_size=min(per_step, 4),
        gradient_accumulation_steps=max(1, math.ceil(per_step / 4)),
        lmbda=1.0, beta=1.0, seq_kd=False, temperature=float(s["temperature"]),
        max_new_tokens=int(s["max_new_tokens"]), max_length=int(spec["max_tokens"]), **common_args(spec, s))
    kw = common.template_kwargs(rows)
    data = [{"messages": x["prompt"] + [{"role": "assistant", "content": x["reference"]}],
             **({"chat_template_kwargs": kw} if kw else {})} for x in items]
    return lambda cb: GKDTrainer(model=spec["base_model"], teacher_model=s["teacher"], args=cfg,
                                 train_dataset=Dataset.from_list(data), peft_config=lora(spec), callbacks=[cb])


BUILD = {"sft": sft, "rl": grpo, "opd": gkd}


def run(spec: dict[str, Any], rows: list[dict[str, Any]], out: str) -> None:
    method = spec["method"]
    if method not in BUILD:
        raise ValueError(f"TRL here runs {', '.join(BUILD)}, not {method}")
    s = common.settings(spec)
    stopped = [False]
    trainer = BUILD[method](spec, rows, s)(reporter(stopped))
    common.log(f"TRL {method}: {type(trainer).__name__} on {spec['base_model']}")
    trainer.train()
    trainer.save_model(out)
    common.finish(out, method=method, steps=trainer.state.global_step, stopped_early=stopped[0])


if __name__ == "__main__":
    common.main(run)
