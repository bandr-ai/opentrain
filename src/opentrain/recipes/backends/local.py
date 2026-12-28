"""Local: LoRA SFT on your own GPU (CUDA), Apple silicon (MPS) or, slowly, CPU, with TRL and PEFT.

For people who would rather spend electricity than dollars, or whose data may not leave the
machine. Like the Tinker backend it trains in a detached worker
(``python -m opentrain.recipes.backends.local <job.json>``) that reports into the shared job file, so the
job survives the CLI exiting and ``opentrain job ps`` works from any shell. The checkpoint is a
PEFT adapter folder, ``.opentrain/models/<job_id>/adapter``, which ``opentrain serve`` hands to
``vllm serve --enable-lora``.

Docs relied on (read 2026-11-25): TRL 1.18 SFTTrainer, including tool-calling datasets
(``messages`` with ``tool_calls`` plus a ``tools`` column), ``assistant_only_loss`` and PEFT:
https://huggingface.co/docs/trl/sft_trainer and https://huggingface.co/docs/trl/dataset_formats
(``Dataset.from_list(rows, on_mixed_types="use_json")`` needs datasets>=4.7 for the tool schemas).

Unsloth: on a GPU its Python package trains on (NVIDIA through CUDA, AMD through ROCm, Intel through XPU:
unsloth.ai/docs/get-started/install, /basics/amd, /get-started/install/intel), with ``unsloth`` installed, SFT loads
the model with Unsloth's loader and the settings its guides give and OpenTrain's Modal runner uses
(``frameworks/runners/unsloth_run``: 16-bit LoRA, its projections, dropout 0, no bias, Unsloth's gradient
checkpointing, the loss on the answers only). On Apple silicon Unsloth trains on MLX (``unsloth_mlx``: its own
environment through uv, 8x faster than TRL on MPS for the same 0.8B job here). On a CPU the TRL path below, and the
estimate says what Unsloth runs on and what the same run costs on Modal with it (``LocalBackend.advice``). A job that
names the own loop keeps TRL.

Run end to end (2026-12-21): TRL SFT on Apple silicon (MPS), Qwen3.5-0.8B, 32 rows in 30 s, then served with
``opentrain model run``; rejection sampling and RL through ``gpu_train`` on an NVIDIA L4 (CUDA), Qwen3.5-0.8B.
Unverified: ``assistant_only_loss=True`` needs a chat template with generation markers; TRL
patches known families such as Qwen3 and errors otherwise (set ``extra assistant_only_loss=false``
to train on the whole sequence). bf16 is used only on CUDA devices that report support; MPS and
CPU train in fp32.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from opentrain.kernel.plugs import JobStatus, TrainSpec
from opentrain.recipes.backends import JobStore, check, missing_modules, spec_from_dict, worker_main

DEPS = ("torch", "transformers", "peft", "trl", "datasets")


def device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch, "xpu", None) is not None and torch.xpu.is_available():
        return "xpu"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


UNSLOTH_RUNS_ON = ("NVIDIA GPUs (CUDA), AMD GPUs (ROCm: Radeon RX 5000 to 9000, Instinct MI100 to MI350) and Intel "
                   "GPUs (XPU), and Apple silicon through MLX (unsloth_zoo.mlx)")
"""Where Unsloth's Python package trains, per its docs (install, AMD and Intel pages, read 2026-12-18)."""


def gpu_kind(dev: str | None = None) -> str:
    """nvidia, amd, intel, apple or cpu: whose accelerator this machine trains on."""
    dev = dev or device()
    if dev == "cuda":
        import torch

        return "amd" if getattr(torch.version, "hip", None) else "nvidia"
    return {"xpu": "intel", "mps": "apple"}.get(dev, "cpu")


def unsloth_here(spec: TrainSpec | None = None, dev: str | None = None) -> tuple[bool, str]:
    """Whether local SFT trains with Unsloth here, and why: a GPU its package trains on, the package installed, and
    no job or recipe naming another loop."""
    from opentrain.recipes.frameworks import named

    if spec is not None and named(spec) and named(spec) != "unsloth":
        return False, f"the job names {named(spec)}"
    kind = gpu_kind(dev)
    if kind == "apple":
        import shutil

        if not shutil.which("uv"):
            return False, "Unsloth on Apple silicon runs in its own environment, which needs uv; install uv to use it"
        return True, "Unsloth on Apple silicon (MLX, default)"
    if kind not in ("nvidia", "amd", "intel"):
        return False, f"this machine trains on a CPU; Unsloth's package trains on {UNSLOTH_RUNS_ON}"
    if missing_modules("unsloth"):
        return False, (f"this {kind} GPU is one Unsloth trains on, but it is not installed here (`pip install unsloth`); "
                       "on Modal Unsloth is the default loop")
    return True, f"Unsloth on this {kind} GPU (default)"


class LocalBackend:
    name = "local"

    def __init__(self, state: Path):
        self.state = Path(state)
        self.store = JobStore(state)

    def available(self) -> tuple[bool, str]:
        missing = missing_modules(*DEPS)
        if missing:
            return False, f"missing {', '.join(missing)}: pip install 'opentrain-cli[local]'"
        dev = device()
        if dev == "cpu":
            return True, "ready on CPU only: torch finds no GPU on this machine"
        return True, f"ready on {dev}"

    def estimate(self, spec: TrainSpec) -> float:
        """Your own hardware: no dollars are counted in the spend."""
        check("local", spec)
        return 0.0

    def advice(self, spec: TrainSpec) -> dict[str, Any]:
        """What trains this job here (Unsloth or TRL, and why), and when it is not Unsloth, the same run on Modal
        with it: time and price, from Modal's own estimate."""
        try:
            dev = device()
        except ImportError:
            dev = "cpu"
        ok, why = unsloth_here(spec, dev)
        out: dict[str, Any] = {"framework": "unsloth" if ok else "own", "why": why, "device": dev}
        if ok:
            return out
        out["unsloth_runs_on"] = UNSLOTH_RUNS_ON
        try:
            from dataclasses import replace

            from opentrain.recipes.backends.modal_backend import quote

            q = quote(replace(spec, framework="unsloth"))
            out["cloud"] = {"trainer": "modal", "framework": "unsloth", "gpu": q["gpus"][0],
                            "minutes": q["minutes"], "usd": round(q["usd"], 2),
                            "note": f"the same run on Modal with Unsloth: ~{q['minutes']:.0f} min on {q['gpus'][0]}, "
                                    f"~${q['usd']:.2f} (estimate; set the trainer to modal)"}
        except Exception as exc:  # noqa: BLE001 - advice only
            out["cloud"] = {"trainer": "modal", "note": f"Modal's estimate could not be made here ({exc})"}
        return out

    def launch(self, spec: TrainSpec) -> str:
        check("local", spec)
        ok, why = self.available()
        if not ok:
            raise RuntimeError(f"local backend unavailable: {why}")
        if not Path(spec.data).is_file():
            raise FileNotFoundError(f"training data {spec.data} does not exist")
        use, why = unsloth_here(spec)
        from opentrain.recipes.backends.unsloth_mlx import METHODS as MLX_METHODS

        mac = use and gpu_kind() == "apple" and spec.method in MLX_METHODS
        use = mac or (use and spec.method == "sft" and gpu_kind() != "apple")  # what trains it: Unsloth, else own
        job = self.store.new(self.name, spec, detail="starting worker", framework="unsloth" if use else "own",
                             **({"framework_default": why} if use else {}))
        out = self.state / "models" / job["job_id"]
        self.store.update(job["job_id"], output_dir=str(out))
        if mac:
            from opentrain.recipes.backends import unsloth_mlx

            prefix, env = unsloth_mlx.launcher()
            self.store.update(job["job_id"], trainer_env=f"unsloth_zoo {unsloth_mlx.ZOO[:7]} on MLX (uv)")
            self.store.spawn("opentrain.recipes.backends.unsloth_mlx", job["job_id"], python=prefix, env=env)
            return job["job_id"]
        self.store.spawn("opentrain.recipes.backends.local", job["job_id"])
        return job["job_id"]

    def status(self, job_id: str) -> JobStatus:
        return self.store.status(job_id)

    def cancel(self, job_id: str) -> None:
        """The trainer sees the cancel flag at the end of a step. Before its first step (loading a model can
        take minutes) nothing would look, so the worker is stopped outright."""
        from opentrain.recipes.backends import pid_alive

        self.store.request_cancel(job_id)
        job = self.store.load(job_id)
        if job["state"] not in ("succeeded", "failed", "cancelled") and not job.get("progress") \
                and pid_alive(job.get("pid")):
            from opentrain.serve.gpus import kill_group

            ok, msg = kill_group(int(job["pid"]))
            self.store.log(job["job_id"], f"cancelled before the first step: {msg}")
            if ok:
                self.store.update(job["job_id"], state="cancelled", detail="cancelled before the first step")


def _unsloth_parts(spec: TrainSpec, rows: list[dict[str, Any]]) -> tuple[Any, Any, dict[str, Any], list[dict[str, Any]]]:
    """The model, tokenizer, settings and answer-only examples from the Modal runner's own code
    (``unsloth_run.load``, ``common.answer_only``), so a local Unsloth run is configured exactly as a cloud one."""
    from opentrain.recipes.backends import spec_to_dict
    from opentrain.recipes.frameworks.remote import BACKENDS, RUNNERS

    if str(RUNNERS) not in sys.path:
        sys.path.insert(0, str(RUNNERS))
    if str(BACKENDS) not in sys.path:
        sys.path.append(str(BACKENDS))  # gpu_train and its helpers as loose modules, after every installed package
    import common
    import unsloth  # noqa: F401 - first: it patches transformers, TRL and PEFT as it loads
    import unsloth_run

    sd = spec_to_dict(spec)
    model, tok, how = unsloth_run.load(sd, {})
    data = common.answer_only(sd, rows, getattr(tok, "tokenizer", tok), model=model)
    return model, tok, how, data


def sampling(store: JobStore, job: dict[str, Any]) -> None:
    """Rejection sampling, OPD and RL on this machine's GPU: ``gpu_train.run``, the loop Modal and RunPod run, with
    the grader sandboxed (a python reward runs in a child process here, as in evals)."""
    from opentrain.recipes.backends import gpu_train, spec_to_dict
    from opentrain.recipes.backends.algorithm import facts_of, metrics_of
    from opentrain.recipes.backends.modal_backend import _rows, loop_row, template_rows
    from opentrain.recipes.backends.runtime import fold

    jid = job["job_id"]
    spec = spec_from_dict(job["spec"])
    rows = [loop_row(r, spec.method) for r in template_rows(spec, _rows(spec.data))]
    adapter = Path(job["output_dir"]) / "adapter"
    store.log(jid, f"{len(rows)} prompts; {spec.method} on {spec.base_model} with gpu_train on this machine")

    def emit(ev: dict[str, Any]) -> None:
        if ev["event"] == "step":
            total = ev.get("total") or 1
            extra = {k: ev[k] for k in ("reward", "kl") if k in ev}
            shown = f" · reward {ev['reward']:.0%}" if "reward" in ev else ""
            store.update(jid, progress=round(ev["step"] / total, 4), loss=ev["loss"], metrics=metrics_of(ev),
                         detail=f"step {ev['step']}/{total} · loss {ev['loss']:.3f}{shown}", **extra)
            store.log(jid, f"step {ev['step']}/{total} loss {ev['loss']:.4f}"
                           + "".join(f" {k}={v}" for k, v in extra.items()))
        elif ev["event"] == "log":
            store.log(jid, ev["note"])
            store.update(jid, detail=ev["note"], **facts_of(ev))
            if ev.get("match"):
                store.update_with(jid, lambda j: {"runtime": fold(j.get("runtime") or {}, ev)})
        elif ev["event"] == "notice":
            store.log(jid, f"notice: {ev.get('text')}")
        elif ev["event"] == "checkpoint":
            store.log(jid, f"saved at step {ev['step']} ({ev['path']})")

    grade = gpu_train.grader_fn((spec.extra or {}).get("grader"), inprocess=False)
    from opentrain.recipes.backends.algorithm import NothingKept

    try:
        summary = gpu_train.run(spec_to_dict(spec), rows, str(adapter), emit, grade,
                                should_stop=lambda: store.cancel_requested(jid))
    except NothingKept as exc:
        if not store.cancel_requested(jid):
            raise
        store.update(jid, state="cancelled", detail=f"cancelled; {exc}")
        return
    stopped = store.cancel_requested(jid)
    store.update(jid, state="cancelled" if stopped else "succeeded", progress=None if stopped else 1.0,
                 checkpoint=str(adapter), cost_usd=0.0, trained_with="own loop (gpu_train)", summary=summary,
                 **({"partial": {"step": summary["step"], "of": int(gpu_train.settings(spec_to_dict(spec))["steps"]),
                                 "why": "the student's answers collapsed"}} if summary.get("stopped_on_collapse") else {}),
                 detail=("cancelled; the adapter as it stood is kept at " if stopped else
                         f"stopped at step {summary['step']}, the last before the answers collapsed; adapter at "
                         if summary.get("stopped_on_collapse") else "done; adapter at ")
                        + str(adapter))


def run(store: JobStore, job: dict[str, Any]) -> None:
    jid = job["job_id"]
    spec = spec_from_dict(job["spec"])
    if spec.method != "sft":
        return sampling(store, job)
    use, why = unsloth_here(spec)
    if use:
        try:
            import unsloth  # noqa: F401 - before transformers and TRL, which it patches
        except Exception as exc:  # noqa: BLE001 - said, and TRL trains instead
            use, why = False, f"unsloth failed before training: {type(exc).__name__}: {exc}; retried with own loop"
            store.log(jid, why)
            store.update(jid, framework="own", framework_fallback={"from": "unsloth", "to": "own", "note": why})
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer

    from opentrain.recipes.backends.tinker import hf_messages, read_examples

    out = Path(job["output_dir"])
    dev = device()
    store.log(jid, f"device {dev}; base {spec.base_model}; LoRA rank {spec.lora_rank}")

    from opentrain.recipes.backends.modal_backend import template_rows

    rows = template_rows(spec, [{"messages": hf_messages(r["messages"]), "tools": r.get("tools") or []}
                                for r in read_examples(spec.data)])
    model = tok = None
    if use:
        try:
            model, tok, how, examples = _unsloth_parts(spec, rows)
            rows = examples
            store.log(jid, f"Unsloth: {how}")
        except Exception as exc:  # noqa: BLE001 - before any step: TRL trains instead, and says so
            use = False
            why = f"unsloth failed before training: {type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}; retried with own loop"
            store.log(jid, why)
            store.update(jid, framework="own", framework_fallback={"from": "unsloth", "to": "own", "note": why})
    store.log(jid, f"trains with {'unsloth' if use else 'TRL'}: {why}")
    dataset = Dataset.from_list(rows, on_mixed_types="use_json")

    import torch

    from opentrain.recipes.backends.checkpoints import (
        Cadence,
        Deadline,
        kept_note,
        latest,
        plan,
        save_record,
        saved_note,
        trainer_callback,
    )

    every = plan(spec.extra)
    bf16 = dev == "cuda" and torch.cuda.is_bf16_supported()
    from opentrain.recipes.backends.runtime import resolve_batch

    # the same resolution as every other trainer: a pinned micro-batch is honoured (lowered to a divisor if it
    # must be, and said); "auto" stays at 1 on this machine, where a probe would cost more than it saves
    want = spec.extra.get("device_batch")
    batch = resolve_batch(spec.batch_size, None if isinstance(want, str) else want)
    if batch["note"]:
        store.log(jid, f"notice: {batch['note']}")
    if isinstance(want, str) or want is None:
        store.log(jid, "micro-batch 1 (no probe on a local machine; set device_batch to pin one)")
    config = SFTConfig(
        output_dir=str(out / "checkpoints"),  # resumable saves next to the adapter; the newest few are kept
        save_total_limit=every["keep"],
        num_train_epochs=spec.epochs,
        per_device_train_batch_size=batch["device_batch"],
        gradient_accumulation_steps=batch["accumulation"],
        learning_rate=spec.learning_rate,
        max_length=spec.max_tokens,
        # Unsloth's rows are already masked to the answers (labels); TRL masks them itself
        assistant_only_loss=False if use else bool(spec.extra.get("assistant_only_loss", True)),
        packing=False,
        **({"gradient_checkpointing": False} if use else {}),  # Unsloth checkpoints the model itself
        bf16=bf16,
        use_cpu=dev == "cpu",
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        seed=int(spec.extra.get("seed", 0)),
    )
    lora = LoraConfig(r=spec.lora_rank, lora_alpha=2 * spec.lora_rank, lora_dropout=0.0,
                      target_modules="all-linear", task_type="CAUSAL_LM")

    class Report(TrainerCallback):
        """Mirror the trainer's progress into the job file; stop at the next step when asked to."""

        cancelled = False

        def on_log(self, args, state, control, logs=None, **kwargs):
            total = state.max_steps or 1
            store.update(jid, progress=round(state.global_step / total, 4), loss=(logs or {}).get("loss"),
                         detail=f"step {state.global_step}/{total} on {dev}")
            store.log(jid, f"step {state.global_step}/{total} {logs}")

        def on_step_end(self, args, state, control, **kwargs):
            if store.cancel_requested(jid):
                Report.cancelled = True
                control.should_training_stop = True
            return control

    def saved(step: int) -> None:
        store.log(jid, f"{saved_note(step)} ({out / 'checkpoints' / f'checkpoint-{step}'})")
        store.update(jid, **save_record(step, str(out / "checkpoints" / f"checkpoint-{step}"), spec.extra))

    saves = trainer_callback(Cadence(every["every_steps"], every["every_minutes"]), Deadline(None),
                             on_saved=saved, on_cap=lambda step: None)  # this machine has no hard time limit
    if use:
        trainer = SFTTrainer(model=model, processing_class=tok, args=config, train_dataset=dataset,
                             callbacks=[Report(), saves])
    else:
        trainer = SFTTrainer(model=spec.base_model, args=config, train_dataset=dataset, peft_config=lora,
                             callbacks=[Report(), saves])
    resume = latest(str(out.parent / spec.extra["resume_from"] / "checkpoints")) if spec.extra.get("resume_from") \
        else None
    if resume:
        store.log(jid, f"resuming from the save at step {resume[0]}")
    trainer.train(resume_from_checkpoint=resume[1] if resume else None)
    if Report.cancelled:
        kept = latest(str(out / "checkpoints"))
        store.log(jid, "cancelled")
        store.update(jid, state="cancelled", detail=f"cancelled; {kept_note(kept[0], jid)}" if kept
                     else "cancelled; no adapter saved")
        return
    adapter = out / "adapter"
    trainer.save_model(str(adapter))
    store.log(jid, f"adapter saved: {adapter}")
    from opentrain.recipes.backends.adapter_names import align

    try:
        layers = align(adapter, spec.base_model)
    except Exception as exc:  # noqa: BLE001 - a check, never a reason to lose the adapter
        layers = {"ok": None, "note": f"the adapter's layer names were not checked ({exc})"}
    store.log(jid, layers["note"])
    said = "trained with unsloth (default)" if use else "trained with own loop" + (
        f" ({why})" if why.startswith("unsloth failed") else "")
    warn = f"Warning: {layers['note']} · " if layers.get("ok") is False else ""
    store.update(jid, state="succeeded", progress=1.0, checkpoint=str(adapter), cost_usd=0.0, trained_with=said,
                 adapter_layers=layers,
                 detail=f"{warn}done on {dev}; adapter at {adapter} · {said}"
                        + (f" · {layers['note']}" if layers.get("ok") else ""))


if __name__ == "__main__":
    raise SystemExit(worker_main(sys.argv[1:], run))
