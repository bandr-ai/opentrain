"""Unsloth on the GPU: every method OpenTrain trains on a GPU with TRL, on a model Unsloth loaded and wrapped.
SFT with ``SFTTrainer``, RL with ``GRPOTrainer`` sampling from Unsloth's own vLLM engine in the same process
(``fast_inference``: one copy of the weights, the LoRA applied in place), OPD with ``GKDTrainer``. The settings
are TRL's runner's (``trl_run``), so a recipe means the same thing under both; only the loader differs. See
``frameworks/unsloth.py``. ``unsloth`` is imported before transformers, TRL and PEFT: it patches them as it
loads, and warns that training is slower otherwise."""

from __future__ import annotations

import os
from typing import Any

import common

FASTPATH = "/vol/fastpath"
NOTICES: list[Any] = []


def kernels(spec: dict[str, Any]) -> dict[str, Any]:
    """The kernel packages the model's fast paths use, from the wheels built for this torch (``fastpath``);
    found without importing transformers."""
    if (spec.get("extra") or {}).get("kernels") == "off" or not os.path.isdir(FASTPATH):
        return {}
    import fastpath

    try:
        _, sources = fastpath.modeling_sources(spec["base_model"])
        return fastpath.install(FASTPATH, fastpath.wanted_in(sources), lambda t: common.emit("notice", text=t))
    except Exception as e:  # noqa: BLE001 - the run goes on: the libraries' own fallback still trains
        common.log(f"could not check the model's kernel packages ({type(e).__name__}: {e})")
        return {}


def load(spec: dict[str, Any], s: dict[str, Any]):
    """The model and tokenizer from Unsloth's loader, LoRA attached. 16-bit LoRA unless extra.load_in_4bit
    (QLoRA). RL also starts Unsloth's vLLM engine on the same weights (extra.fast_inference false: TRL starts
    its own colocated vLLM instead)."""
    from unsloth import FastLanguageModel

    extra = spec.get("extra") or {}
    four = bool(extra.get("load_in_4bit"))
    r = int(spec["lora_rank"])
    kw: dict[str, Any] = {"model_name": spec["base_model"], "max_seq_length": int(spec["max_tokens"]),
                          "dtype": None, "load_in_4bit": four, "load_in_16bit": not four, "full_finetuning": False}
    fast = spec["method"] == "rl" and extra.get("fast_inference", True) is not False
    if fast:
        kw.update(fast_inference=True, max_lora_rank=r, gpu_memory_utilization=float(s.get("vllm_memory", 0.5)))
    model, tokenizer = FastLanguageModel.from_pretrained(**kw)
    targets: dict[str, Any] = {"target_modules": common.lora_targets(spec)}
    if fast and _has_vision(model):
        # vLLM applies LoRA to the language layers only, so when Unsloth's engine samples, a vision-language base's
        # adapter skips its vision tower. Named by family: Unsloth reads "all-linear" as every family, vision too;
        # a list of modules becomes the nearest families (its attention names, its MLP names)
        switches = common.lora_switches(spec)
        targets = {"target_modules": None, "finetune_vision_layers": False, "finetune_language_layers": True,
                   "finetune_attention_modules": switches.get("train_attn", True),
                   "finetune_mlp_modules": switches.get("train_mlp", True)}
    model = FastLanguageModel.get_peft_model(
        model, r=r, lora_alpha=2 * r, lora_dropout=0.0, bias="none",
        use_gradient_checkpointing=extra.get("gradient_checkpointing", "unsloth"),
        random_state=int(extra.get("seed", 0)), **targets)
    return model, tokenizer, {"load_in_4bit": four, "fast_inference": fast}


def _has_vision(model) -> bool:
    cfg = getattr(model, "config", None)
    return getattr(cfg, "vision_config", None) is not None


def sft(spec, rows, s, model, tokenizer, batch):
    import trl_run
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    data = common.sft_examples(spec, rows, getattr(tokenizer, "tokenizer", tokenizer))
    cfg = SFTConfig(num_train_epochs=spec["epochs"], per_device_train_batch_size=batch["device_batch"],
                    gradient_accumulation_steps=batch["accumulation"], lr_scheduler_type="cosine",
                    warmup_steps=0.05, max_length=int(spec["max_tokens"]), packing=False,
                    include_num_input_tokens_seen="non_padding", **args(spec))
    return lambda cb: SFTTrainer(model=model, processing_class=tokenizer, args=cfg,
                                 train_dataset=Dataset.from_list(data), callbacks=[cb]), trl_run


def grpo(spec, rows, s, model, tokenizer, batch):
    import trl_run
    from datasets import Dataset
    from trl import GRPOTrainer

    cfg, items, reward = trl_run.grpo_parts(spec, rows, s)
    _ours(cfg, spec)
    return lambda cb: GRPOTrainer(model=model, processing_class=tokenizer, reward_funcs=reward, args=cfg,
                                  train_dataset=Dataset.from_list(items), callbacks=[cb]), trl_run


def gkd(spec, rows, s, model, tokenizer, batch):
    import trl_run
    from datasets import Dataset
    from trl.experimental.gkd import GKDTrainer

    cfg, data = trl_run.gkd_parts(spec, rows, s)
    _ours(cfg, spec)
    return lambda cb: GKDTrainer(model=model, teacher_model=s["teacher"], processing_class=tokenizer, args=cfg,
                                 train_dataset=Dataset.from_list(data), callbacks=[cb]), trl_run


def args(spec: dict[str, Any]) -> dict[str, Any]:
    import trl_run

    out = trl_run.common_args(spec, {})
    out["output_dir"] = "/tmp/unsloth-out"
    # what every other OpenTrain path trains with: Unsloth's patched configs would switch to 8-bit AdamW
    out["optim"] = (spec.get("extra") or {}).get("optim", "adamw_torch_fused")
    return out


def _ours(cfg, spec: dict[str, Any]) -> None:
    """Hold a TRL config Unsloth patched to OpenTrain's choices where Unsloth's defaults differ."""
    for k, v in args(spec).items():
        if k != "output_dir":
            setattr(cfg, k, v)


BUILD = {"sft": sft, "rl": grpo, "opd": gkd}


def run(spec: dict[str, Any], rows: list[dict[str, Any]], out: str) -> None:
    method = spec["method"]
    if method not in BUILD:
        raise ValueError(f"Unsloth here runs {', '.join(BUILD)}, not {method}")
    got = kernels(spec)
    s = common.settings(spec)
    import runtime

    notices = runtime.Notices(lambda text: common.emit("notice", text=text)).start()
    import unsloth  # first: it patches transformers, TRL and PEFT as it loads

    version = getattr(unsloth, "__version__", "?")
    common.log(f"Unsloth {version}" + (f"; kernels {got}" if got else ""))
    model, tokenizer, how = load(spec, s)
    extra = spec.get("extra") or {}
    # SFT's micro-batch, resolved the way every SFT path does it (RL and OPD size theirs from the recipe)
    batch = runtime.resolve_batch(int(spec["batch_size"]), extra.get("device_batch", "auto")) if method == "sft" \
        else None
    if batch and batch["note"]:
        common.emit("notice", text=batch["note"])
    make, trl_run = BUILD[method](spec, rows, s, model, tokenizer, batch)
    trl_run.NOTICES[:] = [notices]  # its reporter stops the notices once the run is under way
    stopped = [False]
    trainer = make(trl_run.reporter(stopped))
    common.log(f"Unsloth {method}: {type(trainer).__name__} on {spec['base_model']}"
               + (" (4-bit QLoRA)" if how["load_in_4bit"] else " (16-bit LoRA)")
               + (", sampling on Unsloth's vLLM engine" if how["fast_inference"] else ""))
    found, capped = common.durable(trainer, spec, out)  # saves on the volume; goes on from extra.resume_from
    resume = found[1] if found else None

    def train() -> None:
        trainer.train(resume_from_checkpoint=resume)

    if method == "sft":
        steps = runtime.planned_steps(trainer, spec["epochs"], spec["batch_size"])
        if batch["auto"]:  # the rule every SFT path shares (runtime.auto_batch)
            hint = (extra.get("runtime_hint") or {}).get(runtime.device_name())
            batch = runtime.auto_batch(trainer, int(spec["batch_size"]), steps, common.log, hint=hint,
                                       resume=resume) or batch

        def said(b: dict[str, Any]) -> None:
            common.emit("settings", settings={**runtime.settings_of(trainer, b, max_length=spec["max_tokens"],
                                                                    steps_planned=steps or None),
                                              "framework": f"unsloth {version}", **how})

        said(batch)
        runtime.train_fitting(trainer, batch, train, common.log, said)
    else:
        common.emit("settings", settings={"framework": f"unsloth {version}", "method": method,
                                          "optim": trainer.args.optim, **how})
        train()
    trainer.save_model(out)
    common.finish(out, method=method, steps=trainer.state.global_step, stopped_early=stopped[0],
                  **({"stopped_at_cap": True, "step": trainer.state.global_step} if capped else {}),
                  **({"resumed_from": found[0]} if found else {}))


if __name__ == "__main__":
    common.main(run)
