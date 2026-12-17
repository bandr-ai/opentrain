"""Unsloth on the GPU (unsloth 2026.12.9): SFT with LoRA, Unsloth's loader and adapter, TRL's ``SFTTrainer``.
See ``frameworks/unsloth.py``. ``unsloth`` is imported before transformers, TRL and PEFT: it patches them when
it loads, and warns that training is slower otherwise."""

from __future__ import annotations

import os
from typing import Any

import common

NOTICES: list[Any] = []
FASTPATH = "/vol/fastpath"


def kernels(spec: dict[str, Any]) -> dict[str, Any]:
    """The kernel packages the model's fast paths use, from the wheels built for this torch (``fastpath``);
    read without importing transformers."""
    if (spec.get("extra") or {}).get("kernels") == "off" or not os.path.isdir(FASTPATH):
        return {}
    import fastpath

    try:
        _, sources = fastpath.modeling_sources(spec["base_model"])
        return fastpath.install(FASTPATH, fastpath.wanted_in(sources), lambda t: common.emit("notice", text=t))
    except Exception as e:  # noqa: BLE001 - the run goes on: the libraries' own fallback still trains
        common.log(f"could not check the model's kernel packages ({type(e).__name__}: {e})")
        return {}


def run(spec: dict[str, Any], rows: list[dict[str, Any]], out: str) -> None:
    if spec["method"] != "sft":
        raise ValueError(f"Unsloth here runs sft, not {spec['method']}")
    got = kernels(spec)
    import runtime

    NOTICES[:] = [runtime.Notices(lambda text: common.emit("notice", text=text)).start()]
    import unsloth  # first: it patches transformers, TRL and PEFT as it loads
    from unsloth import FastLanguageModel

    from_version = getattr(unsloth, "__version__", "?")
    common.log(f"Unsloth {from_version}" + (f"; kernels {got}" if got else ""))
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer

    extra = spec.get("extra") or {}
    four = bool(extra.get("load_in_4bit"))
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=spec["base_model"], max_seq_length=int(spec["max_tokens"]), dtype=None,
        load_in_4bit=four, load_in_16bit=not four, full_finetuning=False)
    r = int(spec["lora_rank"])
    model = FastLanguageModel.get_peft_model(
        model, r=r, lora_alpha=2 * r, lora_dropout=0.0, bias="none", target_modules=common.lora_targets(spec),
        use_gradient_checkpointing=extra.get("gradient_checkpointing", "unsloth"),
        random_state=int(extra.get("seed", 0)))
    data = common.sft_examples(spec, rows, getattr(tokenizer, "tokenizer", tokenizer))
    batch = runtime.resolve_batch(int(spec["batch_size"]), extra.get("device_batch", "auto"))
    if batch["note"]:
        common.emit("notice", text=batch["note"])
    stopped = [False]

    class Report(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kw):
            logs = logs or {}
            if "loss" in logs:
                if state.global_step >= 3 and NOTICES:
                    NOTICES[0].stop()
                common.step(state.global_step, state.max_steps, logs.get("loss"),
                            token_acc=logs.get("mean_token_accuracy"), tokens=logs.get("num_input_tokens_seen"))

        def on_step_end(self, args, state, control, **kw):
            if common.stop_requested() and not stopped[0]:
                stopped[0] = True
                control.should_training_stop = True
                common.log("asked to stop early: saving the adapter")

    cfg = SFTConfig(
        output_dir="/tmp/unsloth-out", num_train_epochs=spec["epochs"],
        per_device_train_batch_size=batch["device_batch"], gradient_accumulation_steps=batch["accumulation"],
        learning_rate=float(spec["learning_rate"]), lr_scheduler_type="cosine", warmup_steps=0.05,
        max_length=int(spec["max_tokens"]), packing=False, include_num_input_tokens_seen="non_padding",
        bf16=True, logging_steps=1, save_strategy="no", report_to="none", seed=int(extra.get("seed", 0)),
        # what every other OpenTrain path trains with: Unsloth's patched config would switch to 8-bit AdamW
        optim=extra.get("optim", "adamw_torch_fused"))
    trainer = SFTTrainer(model=model, processing_class=tokenizer, args=cfg, train_dataset=Dataset.from_list(data),
                         callbacks=[Report()])
    common.log(f"Unsloth sft: {type(trainer).__name__} on {spec['base_model']}")
    steps = runtime.planned_steps(trainer, spec["epochs"], spec["batch_size"])
    if batch["auto"]:  # the rule every SFT path shares (runtime.auto_batch)
        hint = (extra.get("runtime_hint") or {}).get(runtime.device_name())
        batch = runtime.auto_batch(trainer, int(spec["batch_size"]), steps, common.log, hint=hint) or batch

    def said(b: dict[str, Any]) -> None:
        common.emit("settings", settings={**runtime.settings_of(trainer, b, max_length=spec["max_tokens"],
                                                                steps_planned=steps or None),
                                          "framework": f"unsloth {from_version}", "load_in_4bit": four})

    said(batch)
    runtime.train_fitting(trainer, batch, trainer.train, common.log, said)
    trainer.save_model(out)
    common.finish(out, method="sft", steps=trainer.state.global_step, stopped_early=stopped[0])


if __name__ == "__main__":
    common.main(run)
