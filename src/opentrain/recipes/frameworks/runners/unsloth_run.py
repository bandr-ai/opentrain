"""Unsloth on the GPU: every method OpenTrain trains on a GPU with TRL, on a model Unsloth loaded and wrapped.
SFT with ``SFTTrainer``, RL with ``GRPOTrainer`` sampling from Unsloth's own vLLM engine in the same process
(``fast_inference``: one copy of the weights, the LoRA applied in place), OPD with ``GKDTrainer``. The settings
are TRL's runner's (``trl_run``), so a recipe means the same thing under both; the loader and what Unsloth's docs
set differ. See ``frameworks/unsloth.py``. ``unsloth`` is imported before transformers, TRL and PEFT: it patches
them as it loads, and warns that training is slower otherwise.

As Unsloth's docs set it (unsloth.ai/docs: models/qwen3.5/fine-tune, fine-tuning-llms-guide/lora-hyperparameters-guide,
reinforcement-learning-rl-guide), unless the recipe sets it: LoRA on q,k,v,o,gate,up,down (the ones the model has),
alpha 2r, dropout 0, bias none, ``use_gradient_checkpointing="unsloth"`` (and the trainer's own switch off, so it
is not replaced), weight decay 0.01, 5% warmup, the guide's learning rate only when none was set; the loss on the
answers only (``common.answer_only``: what ``train_on_responses_only`` does, from the model's own template); RL
loads with ``fast_inference`` and, when that fails, again without it; QLoRA where a model guide advises against it
runs as asked with the guide's warning. Kept from OpenTrain: no packing, fused AdamW."""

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


DOCS_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
"""The layers Unsloth's LoRA guide trains (unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide):
every attention and MLP projection, for a recipe that names no lora_target."""

QLORA_ADVISED_AGAINST = (
    (("qwen3.5", "qwen3_5"), "Unsloth's Qwen3.5 guide advises against QLoRA (4-bit) for Qwen3.5, dense or MoE, because "
                             "of higher quantization differences; bf16 LoRA is its recommendation "
                             "(unsloth.ai/docs/models/qwen3.5/fine-tune)"),
)
"""What Unsloth's own model guides say about 4-bit QLoRA on a family: said when a run asks for it, never refused."""


def _qlora_warning(model_id: str, model_type: str | None) -> str | None:
    names = (model_id or "").lower(), (model_type or "").lower()
    return next((why for keys, why in QLORA_ADVISED_AGAINST if any(k in n for k in keys for n in names)), None)


def _model_type(model) -> str | None:
    return getattr(getattr(model, "config", None), "model_type", None)


def targets(spec: dict[str, Any], model) -> Any:
    """LoRA's target modules: the recipe's lora_target, whose default is every linear layer, as on every other
    loop: the layers are the recipe's choice, so switching framework never changes what is trained. Unsloth's
    guides list q/k/v/o/gate/up/down (``DOCS_TARGETS``), which on a hybrid model such as Qwen3.5 leaves out the
    attention of its linear-attention layers; a recipe that wants the guide's list names it."""
    extra = spec.get("extra") or {}
    if extra.get("lora_target") not in (None, ""):
        return common.lora_targets(spec)
    return "all-linear"


def _from_pretrained(kw: dict[str, Any]):
    from unsloth import FastLanguageModel

    return FastLanguageModel.from_pretrained(**kw)


def load(spec: dict[str, Any], s: dict[str, Any], start: str | None = None):
    """The model and tokenizer from Unsloth's loader, LoRA attached as Unsloth's guides set it: 16-bit LoRA unless
    extra.load_in_4bit (QLoRA, with the model guide's warning when it advises against it), rank-sized alpha,
    dropout 0, no bias, Unsloth's own gradient checkpointing. RL also starts Unsloth's vLLM engine on the same
    weights (``fast_inference``); when loading with it fails, the run says why and loads again without it (TRL
    then samples on its own colocated vLLM). extra.fast_inference false skips the engine. ``start``: an earlier run's
    adapter to go on from; the LoRA takes its rank, alpha and layers, then its weights."""
    from unsloth import FastLanguageModel

    extra = spec.get("extra") or {}
    four = bool(extra.get("load_in_4bit"))
    was: dict[str, Any] = {}
    if start:
        import adapter_names

        was = adapter_names.shape(start)
    r = int(was.get("r") or spec["lora_rank"])
    kw: dict[str, Any] = {"model_name": spec["base_model"], "max_seq_length": int(spec["max_tokens"]),
                          "dtype": None, "load_in_4bit": four, "load_in_16bit": not four, "full_finetuning": False}
    fast = spec["method"] == "rl" and extra.get("fast_inference", True) is not False
    fell_back = None
    if fast and start and adapter_names.has_vision_layers(start):
        # the engine's LoRA covers the language layers only, so it cannot sample from an adapter with vision layers
        # (SFT trains every linear layer): TRL's own vLLM does, on the whole adapter
        fast = False
        common.log(f"the adapter of {extra['init_from']} also covers vision layers, which Unsloth's vLLM engine does "
                   "not run: sampling on TRL's colocated vLLM instead")
    if fast:
        try:
            model, tokenizer = _from_pretrained({**kw, "fast_inference": True, "max_lora_rank": r,
                                                 "gpu_memory_utilization": float(s.get("vllm_memory", 0.5))})
        except Exception as e:  # noqa: BLE001 - said, then loaded the way Unsloth's guides load such models
            if "out of memory" in str(e).lower():
                raise
            fell_back = f"{type(e).__name__}: {str(e).splitlines()[0][:300] if str(e) else ''}"
            common.log(f"Unsloth could not load {spec['base_model']} with its vLLM engine (fast_inference): "
                       f"{fell_back}; loading with fast_inference=False, as its RL guide does for models its engine "
                       "does not run (sampling on TRL's colocated vLLM)")
            _free()
            fast = False
    if not fast:
        model, tokenizer = _from_pretrained(kw)
    _keep_template(spec["base_model"], tokenizer)
    if four and (why := _qlora_warning(spec["base_model"], _model_type(model))):
        common.log(f"warning: 4-bit QLoRA as asked; {why}")
        common.emit("notice", text=why)
    lora: dict[str, Any] = {"target_modules": was.get("target_modules") or targets(spec, model)}
    if fast and _has_vision(model):
        # vLLM applies LoRA to the language layers only, so when Unsloth's engine samples, a vision-language base's
        # adapter skips its vision tower. Named by family: Unsloth reads "all-linear" as every family, vision too;
        # a list of modules becomes the nearest families (its attention names, its MLP names)
        switches = common.lora_switches(spec)
        lora = {"target_modules": None, "finetune_vision_layers": False, "finetune_language_layers": True,
                "finetune_attention_modules": switches.get("train_attn", True),
                "finetune_mlp_modules": switches.get("train_mlp", True)}
    import runtime

    tune = runtime.tuning(extra, r)  # the guide: alpha = r or 2r (OpenTrain's loops use 2r), dropout 0
    alpha = was.get("lora_alpha") or tune["lora_alpha"]
    model = FastLanguageModel.get_peft_model(
        model, r=r, lora_alpha=alpha, lora_dropout=tune["lora_dropout"], bias="none",
        use_gradient_checkpointing=extra.get("gradient_checkpointing", "unsloth"),
        random_state=int(extra.get("seed", 0)), **lora)
    if start:
        n = adapter_names.into_model(model, start)
        common.log(f"goes on from the adapter of {extra['init_from']} ({n} tensors, rank {r}); the optimizer starts fresh")
    how = {"load_in_4bit": four, "fast_inference": fast, "lora_alpha": alpha,
           "lora_targets": lora["target_modules"] if lora["target_modules"] is not None else "language layers"}
    if start:
        how["init_from"] = extra["init_from"]
    if fell_back:
        how["fast_inference_failed"] = fell_back
    return model, tokenizer, how


def _keep_template(base: str, tokenizer: Any) -> None:
    """Unsloth's loader can hand back a base model's tokenizer without the chat template the model's own repo
    ships (it loads its own copy of some models): training, serving and evals all render with the model's own
    template, so it is taken from there when the loaded one has none."""
    tok = getattr(tokenizer, "tokenizer", tokenizer)
    if not hasattr(tok, "chat_template") or tok.chat_template:
        return
    try:
        from transformers import AutoTokenizer

        own = AutoTokenizer.from_pretrained(base).chat_template
    except Exception as e:  # noqa: BLE001 - said; the run then fails on the missing template as before
        common.log(f"the loaded tokenizer has no chat template and {base}'s could not be read: {type(e).__name__}: {e}")
        return
    if own:
        tok.chat_template = own
        if tok is not tokenizer and hasattr(tokenizer, "chat_template"):
            tokenizer.chat_template = own
        common.log(f"Unsloth's tokenizer had no chat template: using {base}'s own")


def _free() -> None:
    """What a failed engine start left on the GPU, before loading again."""
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def _has_vision(model) -> bool:
    cfg = getattr(model, "config", None)
    return getattr(cfg, "vision_config", None) is not None


def sft(spec, rows, s, model, tokenizer, batch):
    """TRL's SFTTrainer on Unsloth's model, the loss on the answers only: every row rendered by the model's own chat
    template and masked to its assistant turns (``common.answer_only``), which is what Unsloth's
    ``train_on_responses_only`` does, found from the template itself rather than from a family's marker strings,
    and the same for tool calls and multi-turn traces."""
    import trl_run
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    data = common.answer_only(spec, rows, getattr(tokenizer, "tokenizer", tokenizer), model=model)
    cfg = SFTConfig(num_train_epochs=spec["epochs"], per_device_train_batch_size=batch["device_batch"],
                    gradient_accumulation_steps=batch["accumulation"], max_length=int(spec["max_tokens"]), packing=False,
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


LEARNING_RATE = {"sft": 2e-4, "rl": 5e-6, "opd": 5e-6}
"""Unsloth's LoRA guide's starting learning rates (SFT 2e-4; RL, DPO and GRPO 5e-6), used only when neither the
call nor the recipe set one (``extra.learning_rate_default``)."""


def args(spec: dict[str, Any]) -> dict[str, Any]:
    """The trainer config's settings: TRL's runner's, then the recipe's tuning (warmup, schedule, weight decay,
    optimizer, gradient clipping) with Unsloth's guide's values for what the recipe left out: 5% warmup, cosine,
    weight decay 0.01, and the fused AdamW every other path uses (Unsloth's patched configs would switch to 8-bit
    AdamW)."""
    import runtime
    import trl_run

    extra = spec.get("extra") or {}
    out = trl_run.common_args(spec, {})
    out["output_dir"] = "/tmp/unsloth-out"
    tune = runtime.tuning(extra, int(spec.get("lora_rank") or 0), weight_decay=0.01, optim="adamw_torch_fused")
    # SFT takes the guide's warmup and schedule; RL and OPD keep TRL's runner's own unless the recipe set them
    out.update(tune["args"] if spec.get("method") == "sft" else
               {**{k: tune["args"][k] for k in ("weight_decay", "optim")}, **tune["set"]})
    # Unsloth checkpoints the model itself (use_gradient_checkpointing="unsloth": activations offloaded, ~30% less
    # memory); the trainer's own switch would put the plain transformers checkpointing back over it
    out["gradient_checkpointing"] = False
    if extra.get("learning_rate_default") and spec.get("method") in LEARNING_RATE:
        out["learning_rate"] = LEARNING_RATE[spec["method"]]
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
    model, tokenizer, how = load(spec, s, common.start_dir(spec, out))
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
               + f", LoRA on {how['lora_targets']}, alpha {how['lora_alpha']}, Unsloth gradient checkpointing"
               + (", sampling on Unsloth's vLLM engine" if how["fast_inference"] else "")
               + (f", learning rate {trainer.args.learning_rate} (Unsloth's guide; none was set)"
                  if extra.get("learning_rate_default") else ""))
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
    common.finish(out, spec["base_model"], method=method, steps=trainer.state.global_step, stopped_early=stopped[0],
                  **({"stopped_at_cap": True, "step": trainer.state.global_step} if capped else {}),
                  **({"resumed_from": found[0]} if found else {}))


if __name__ == "__main__":
    common.main(run)
