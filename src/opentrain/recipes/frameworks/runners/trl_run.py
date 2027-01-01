"""TRL on the GPU (trl 1.19.0): SFT with ``SFTTrainer``, RL with ``GRPOTrainer`` (vLLM colocated), OPD with
``GKDTrainer`` (``lmbda=1``: every batch is the student's own samples; ``beta=1``: reverse KL to the teacher,
token by token, which is what on-policy distillation minimises). See ``frameworks/trl.py``."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import common


def lora(spec: dict[str, Any]):
    import runtime
    from peft import LoraConfig

    r = int(spec["lora_rank"])
    tune = runtime.tuning(spec.get("extra"), r)
    return LoraConfig(r=r, lora_alpha=tune["lora_alpha"], lora_dropout=tune["lora_dropout"],
                      target_modules=common.lora_targets(spec),
                      task_type="CAUSAL_LM")


def reporter(stopped: list[bool]):
    from transformers import TrainerCallback

    class Report(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kw):
            logs = logs or {}
            if "loss" in logs or "reward" in logs:  # Trainer logs "loss"; GRPO adds "reward", "kl", ...
                if state.global_step >= 3 and NOTICES:  # what the libraries said at start has been said
                    NOTICES[0].stop()
                tokens = logs.get("num_input_tokens_seen")
                common.step(state.global_step, state.max_steps, logs.get("loss"), reward=logs.get("reward"),
                            kl=logs.get("kl"), token_acc=logs.get("mean_token_accuracy"),  # SFT logs token accuracy
                            tokens=tokens)

        def on_evaluate(self, args, state, control, metrics=None, **kw):
            if args.load_best_model_at_end:
                loss = (metrics or {}).get("eval_loss")
                if loss is None or not math.isfinite(loss):
                    raise ValueError(f"epoch {state.epoch}: cannot select a checkpoint from eval_loss={loss}")
                common.emit("validation", step=state.global_step, epoch=state.epoch, val_loss=float(loss))

        def on_epoch_end(self, args, state, control, **kw):
            # Trainer calls this even when interrupted partway through an epoch. Keep the resumable save
            # but don't run (or select on) a partial epoch when the worker is trying to stop.
            if (args.load_best_model_at_end and control.should_training_stop
                    and (stopped[0] or state.global_step < state.max_steps)):
                control.should_evaluate = False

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


sft_examples = common.sft_examples  # shared with every runner that trains SFT on traces


def sft(spec, rows, s):
    import runtime
    from diagnostics import validation_fraction, validation_split

    fraction = validation_fraction(s.get("validation_fraction", 0))
    evaluation = {}
    if fraction:
        train, validation = validation_split(rows, fraction, int(s.get("seed", 0)))
        if not validation:
            raise ValueError("epoch validation needs at least two distinct training groups; "
                             "provide more data or set validation_fraction to 0")
        common.log(f"epoch validation: {len(train)} training rows, {len(validation)} validation rows "
                   "(from training data only, grouped before windowing)")
        # Both sides must have the same answer mask and column layout even when only one contains tool calls.
        data = common.answer_only(spec, train)
        held = common.answer_only(spec, validation)
    else:
        data = sft_examples(spec, rows)

    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    if fraction:
        evaluation["eval_dataset"] = Dataset.from_list(held)
    # the same resolution as OpenTrain's own SFT (``runtime.resolve_batch``): a pinned micro-batch, or "auto"
    # (measured once the model is loaded, in ``run``); the effective batch is never changed
    batch = runtime.resolve_batch(int(spec["batch_size"]), (spec.get("extra") or {}).get("device_batch", "auto"))
    if batch["note"]:
        common.emit("notice", text=batch["note"])
    BATCH[:] = [batch]
    args = common_args(spec, s)
    if fraction:
        args.update(eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
                    metric_for_best_model="eval_loss", greater_is_better=False, prediction_loss_only=True,
                    per_device_eval_batch_size=batch["device_batch"])
    cfg = SFTConfig(num_train_epochs=spec["epochs"], per_device_train_batch_size=batch["device_batch"],
                    gradient_accumulation_steps=batch["accumulation"],
                    max_length=spec["max_tokens"], include_num_input_tokens_seen="non_padding",
                    **args, **runtime.tuning(spec.get("extra"), int(spec["lora_rank"]))["args"])
    return lambda cb: SFTTrainer(model=spec["base_model"], args=cfg, train_dataset=Dataset.from_list(data),
                                 peft_config=lora(spec), callbacks=[cb], **evaluation)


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


def grpo_parts(spec, rows, s):
    """GRPO's config, prompts and reward, whichever loader made the model (TRL's from the name, Unsloth's)."""
    from trl import GRPOConfig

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
    return cfg, items, grpo_reward(common.reward(spec))


def grpo(spec, rows, s):
    from datasets import Dataset
    from trl import GRPOTrainer

    cfg, items, reward = grpo_parts(spec, rows, s)
    return lambda cb: GRPOTrainer(model=spec["base_model"], reward_funcs=reward, args=cfg,
                                  train_dataset=Dataset.from_list(items), peft_config=lora(spec), callbacks=[cb])


def gkd_parts(spec, rows, s):
    """GKD's config and examples (the student's own samples, reverse KL to the teacher), whichever loader made
    the student."""
    from trl.experimental.gkd import GKDConfig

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
    return cfg, data


def gkd(spec, rows, s):
    from datasets import Dataset
    from trl.experimental.gkd import GKDTrainer

    cfg, data = gkd_parts(spec, rows, s)
    return lambda cb: GKDTrainer(model=spec["base_model"], teacher_model=s["teacher"], args=cfg,
                                 train_dataset=Dataset.from_list(data), peft_config=lora(spec), callbacks=[cb])


BUILD = {"sft": sft, "rl": grpo, "opd": gkd}
BATCH: list[dict[str, Any]] = []
"""The SFT batch as resolved before the trainer was built (``runtime.resolve_batch``)."""
NOTICES: list[Any] = []


def run(spec: dict[str, Any], rows: list[dict[str, Any]], out: str) -> None:
    method = spec["method"]
    if method not in BUILD:
        raise ValueError(f"TRL here runs {', '.join(BUILD)}, not {method}")
    s = common.settings(spec)
    import runtime

    stopped = [False]
    NOTICES[:] = [runtime.Notices(lambda text: common.emit("notice", text=text)).start()]
    trainer = BUILD[method](spec, rows, s)(reporter(stopped))
    common.log(f"TRL {method}: {type(trainer).__name__} on {spec['base_model']}")
    found, capped = common.durable(trainer, spec, out)  # saves on the volume; goes on from extra.resume_from
    selecting = method == "sft" and bool(s.get("validation_fraction"))
    if selecting:
        # Trainer deletes the last checkpoint at train end with limit=1 if it differs from the best.
        # Export the best weights for inference, but always resume the optimizer from the latest step.
        trainer.args.save_total_limit = max(2, trainer.args.save_total_limit)
    resume = found[1] if found else None

    def train() -> None:
        trainer.train(resume_from_checkpoint=resume)

    if method == "sft" and BATCH:
        batch = BATCH[0]
        steps = runtime.planned_steps(trainer, spec["epochs"], spec["batch_size"])
        if batch["auto"]:  # the rule every SFT path shares (runtime.auto_batch)
            hint = ((spec.get("extra") or {}).get("runtime_hint") or {}).get(runtime.device_name())
            batch = runtime.auto_batch(trainer, int(spec["batch_size"]), steps, common.log, hint=hint,
                                       resume=resume) or batch

        def said(b: dict[str, Any]) -> None:
            common.emit("settings", settings=runtime.settings_of(trainer, b, max_length=spec["max_tokens"],
                                                                 steps_planned=steps or None))

        said(batch)
        runtime.train_fitting(trainer, batch, train, common.log, said)
    else:
        train()
    selection = {}
    if selecting:
        state = trainer.state
        if state.best_model_checkpoint:
            best = Path(state.best_model_checkpoint)
            # Transformers warns and continues if the saved weights have disappeared. Never label that
            # fallback as the best, for instance when a resumed run references a removed earlier save.
            if not any((best / f"adapter_model.{ext}").is_file() for ext in ("safetensors", "bin")):
                raise RuntimeError(f"selected adapter weights missing at {best}; cannot export the best checkpoint")
            epoch = next((row["epoch"] for row in state.log_history
                          if row.get("step") == state.best_global_step and "eval_loss" in row), None)
            if epoch is None:
                raise RuntimeError(f"no epoch validation result for selected checkpoint {best}")
            selection = {"epoch": epoch, "step": state.best_global_step, "eval_loss": state.best_metric}
            common.log(f"exporting epoch {epoch:g}, step {selection['step']}: lowest validation loss "
                       f"{selection['eval_loss']:.5f}; resume uses the newest save")
        else:
            common.log("no complete epoch was evaluated; exporting the latest weights without a selection")
    trainer.save_model(out)
    common.finish(out, method=method, steps=trainer.state.global_step, stopped_early=stopped[0],
                  **({"stopped_at_cap": True, "step": trainer.state.global_step} if capped else {}),
                  **({"selected_checkpoint": selection} if selection else {}),
                  **({"resumed_from": found[0]} if found else {}))


if __name__ == "__main__":
    common.main(run)
