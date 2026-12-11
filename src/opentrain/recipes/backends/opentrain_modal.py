"""The Modal app OpenTrain runs: LoRA training on a Modal GPU, and vLLM serving that scales to zero.

This file is shipped to Modal as it stands, so it imports only the standard library and ``modal``
at the top; the training and serving libraries are imported inside the functions, in the image.
It is configured by environment variables that ``modal_backend`` sets before importing it (and,
for serving, bakes into the image so the container defines the same function):

* training (the default mode): ``OT_TRAIN_GPU`` picks the GPU. ``train`` is a generator: it yields
  ``started``, then one ``step`` event per logged step (with the loss), a ``checkpoint`` event per
  resumable save (under ``/vol/adapters/<job>/checkpoints``, committed to the volume), then ``done`` with the
  adapter's path on the ``opentrain`` volume, or ``error`` (naming the last save, if any). Near the
  function's time limit a run saves and stops, and ``done`` says ``stopped_at_cap``; ``extra.resume_from``
  (a job id) goes on from that job's newest save. The caller runs it inside
  ``app.run(detach=True)`` and stops the app when it is done or cancelled; if the caller loses its
  connection, the job goes on and the caller follows it through ``EventLog``.
* another framework (``OT_MODAL_MODE=framework``): ``OT_FW`` (JSON, from ``frameworks.remote``) names the
  pinned image, the runner script and the files shipped next to it; ``OT_FW_GPU`` the GPUs. ``train`` yields
  the same events as above, plus ``out`` lines (the framework's own output, not kept in ``EventLog``).
* serving (``OT_MODAL_MODE=serve``): one app per base model, ``opentrain-serve-<base>``, serving
  the base model as ``base`` and every adapter in ``OT_SERVE_ADAPTERS`` (``{name: rank}``) under its
  name, behind ``--api-key`` (the key comes in a secret). The command is ``models.serve_command``'s, built by
  ``modal_backend.deploy`` (``OT_SERVE_CMD_B64``), the same one RunPod and this machine run. It scales to zero
  after ``OT_SERVE_SCALEDOWN`` idle seconds.
* eval (``OT_MODAL_MODE=eval``): ``generate`` loads the model (and one adapter) in vLLM once and answers every
  row of an eval in batches (``batch_gen.run``), yielding the answers in parts; ``OT_EVAL_GPU`` picks the GPUs
  and ``OT_EVAL_TIMEOUT_S`` the time limit (the eval's own deadline). Grading stays where the eval runs.

Docs relied on (read 2026-11-26, pins re-read 2026-12-08): Modal's vLLM example (CUDA 12.9 devel base image,
HF cache volume, a volume on /root/.cache/vllm for vLLM's compile cache), https://modal.com/docs/examples/vllm_inference;
``Function.remote_gen`` and ``App.run``, https://modal.com/docs/reference/modal.Function; TRL's
prompt-completion format, where the loss is on the completion only,
https://huggingface.co/docs/trl/dataset_formats.
"""

from __future__ import annotations

import base64
import json
import os
import re

import modal

MODE = os.environ.get("OT_MODAL_MODE", "train")
VOLUME = "opentrain"
HF_CACHE = "opentrain-hf-cache"
ADAPTERS = "/vol/adapters"
ADAPTER_REFRESH_S = 20


def _runtime_adapter_env(adapters_dir: str) -> dict[str, str]:
    """Mirrors ``opentrain.recipes.models.runtime_adapter_env`` (this file runs on Modal without OpenTrain)."""
    return {"VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True", "VLLM_LORA_RESOLVER_CACHE_DIR": adapters_dir}
TRITON_CACHE = "/vol/triton-cache"

VLLM_CACHE = "opentrain-vllm-cache"

vol = modal.Volume.from_name(VOLUME, create_if_missing=True)
hf = modal.Volume.from_name(HF_CACHE, create_if_missing=True)
mounts = {"/vol": vol, "/root/.cache/huggingface": hf}
# vLLM's torch.compile and CUDA-graph caches: kept across cold starts, as Modal's vLLM example does, so a server
# or sampler does not compile the model again every time a container starts
vllm_mounts = {**mounts, "/root/.cache/vllm": modal.Volume.from_name(VLLM_CACHE, create_if_missing=True)}

# The vLLM version is ``opentrain.recipes.models.SERVE_VLLM`` (the one source for Modal, RunPod and the TRL image):
# ``modal_backend`` sets OT_VLLM before importing this file, and every image carries it, so the container
# defines the same images. The rest are exact versions resolved together for Linux and Python 3.12 against that
# vLLM (vllm 0.34.0 pins torch 2.14.0, torchvision 0.29.0, transformers >=5.16.1,<5.23). Unpinned packages drift
# between a smoke run and the real one; bump these on purpose, all at once. "started" reports what loaded.
# fla-core: the Triton kernels for Qwen3.5's gated-DeltaNet layers (most of its layers). Without it transformers
# runs them on a plain-PyTorch fallback ("The fast path is not available ...") and training is far slower.
# causal-conv1d is left out: it ships only as source that needs nvcc; only the small short convolution stays on torch.
VLLM = os.environ.get("OT_VLLM", "")
if MODE in ("train", "serve", "eval") and not VLLM:
    raise RuntimeError("OT_VLLM is not set: deploy and run this app through OpenTrain (modal_backend sets it)")
TORCH, TRANSFORMERS = "2.14.0", "5.22.2"
SERVE_TRANSFORMERS = os.environ.get("OT_TRANSFORMERS") or TRANSFORMERS  # the setting serve_transformers, else the pin
# liger-kernel: Triton kernels for Qwen3.5's RMSNorm, SwiGLU and RoPE (``use_liger_kernel``, ``extra.liger``). Its fused
# linear cross-entropy stays off: TRL 1.19 refuses it and already scores only the labelled positions with its own
# fused LM head.
TRAIN_PACKAGES = (f"torch=={TORCH}", "torchvision==0.29.0", "pillow==13.0.0", f"transformers=={TRANSFORMERS}",
                  "peft==0.22.0", "trl==1.19.0", "datasets==5.2.0", "accelerate==1.16.0",
                  "fla-core==0.6.1", "liger-kernel==0.8.6")
LOOP_PACKAGES = (f"vllm=={VLLM}", f"transformers=={TRANSFORMERS}", "peft==0.22.0")
SERVE_PACKAGES = (f"vllm=={VLLM}", f"transformers=={SERVE_TRANSFORMERS}")

# The CPU cores and memory (MiB) each function asks for next to its GPU: what ``modal_backend.CPU_RATE`` prices.
CPU, MEMORY = 2.0, 16384


def _cap(env: str, default_h: float) -> int:
    """A function's hard time limit in seconds (Modal allows up to 24 h); ``caps`` reads the same knobs."""
    return int(min(24 * 3600, float(os.environ.get(env) or default_h * 3600)))


TRAIN_TIMEOUT_S = _cap("OT_TRAIN_TIMEOUT_S", 6)
LOOP_TIMEOUT_S = _cap("OT_LOOP_TIMEOUT_S", 12)


WINDOWS = "/vol/windows"
"""Agent traces tokenized into training windows by ``prepare`` (a CPU container, before the GPU starts), one folder
per key (``modal_backend.windows_key``: the rows, the tokenizer, ``max_tokens`` and the windowing code), so a rerun
of the same data never tokenizes again."""
PREPARE_TIMEOUT_S = 3600


def _saves_of(job_id: str) -> str:
    return f"{ADAPTERS}/{job_id}/checkpoints"


def _kept(job_id: str) -> str:
    """What an error should say about the job's last save, so nothing paid for is lost to it."""
    import sys

    sys.path.insert(0, "/root")
    import checkpoints

    found = checkpoints.latest(_saves_of(job_id))
    return f" · {checkpoints.kept_note(found[0], job_id)}" if found else ""


def _secrets() -> list[modal.Secret]:
    env = {k: os.environ[k] for k in ("HF_TOKEN", "OPENTRAIN_SERVE_KEY") if os.environ.get(k)}
    return [modal.Secret.from_dict(env)] if env else []


def gpus(env: str, default: str):
    """A GPU, or a JSON list of GPUs Modal tries in order (whichever has capacity first)."""
    v = os.environ.get(env) or default
    return json.loads(v) if v.startswith("[") else v


EVENTS = "opentrain-events"


class EventLog:
    """Every event a training function yields is also kept in a Modal Dict, so a client that lost its
    connection (a laptop's network blip) can follow the job again by polling: the app runs detached."""

    def __init__(self, job_id: str):
        self.job_id, self.n = job_id, 0
        self.d = modal.Dict.from_name(EVENTS, create_if_missing=True)

    def __call__(self, ev: dict) -> dict:
        try:
            self.d[f"{self.job_id}/{self.n}"] = ev
            self.d[f"{self.job_id}/n"] = self.n + 1
        except Exception:  # noqa: BLE001 - the stream to a connected client still carries it
            pass
        self.n += 1
        return ev

    def stop_requested(self) -> bool:
        """OpenTrain asks a job to end early (its budget ran out) by setting ``<job>/stop``."""
        return bool(self.d.get(f"{self.job_id}/stop", False))


def slug(base: str) -> str:
    """The same as ``modal_backend._slug``: a long name is cut and ends in a short hash of the whole name."""
    s = re.sub(r"[^a-z0-9]+", "-", base.lower()).strip("-")
    if len(s) <= 40:
        return s
    import hashlib

    return f"{s[:32].rstrip('-')}-{hashlib.sha256(base.encode()).hexdigest()[:7]}"


# Every image runs with these: known crashes on Modal GPUs, turned off once here instead of fixed per run.
# - FlashInfer's sampler JIT-compiles on first use and crashed vLLM at start in every bench run (2026-12-08).
# - transformers fetches "hub kernels" from Hugging Face at model load: rate-limited (429) or refused as untrusted,
#   and never needed for LoRA training or vLLM serving.
SAFE_ENV = {"HF_XET_HIGH_PERFORMANCE": "1", "VLLM_USE_FLASHINFER_SAMPLER": "0", "USE_HUB_KERNELS": "0",
            "HF_HUB_DISABLE_KERNELS": "1", "OT_VLLM": VLLM}


if MODE == "train":
    app = modal.App("opentrain-train")
    train_image = (
        modal.Image.debian_slim(python_version="3.12")
        # torchvision and pillow: vision-language bases (Qwen3.5, Gemma 3) load an image processor
        .uv_pip_install(*TRAIN_PACKAGES)
        .env(SAFE_ENV)
        .add_local_file(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu_train.py"),
                        "/root/gpu_train.py")
        .add_local_file(os.path.join(os.path.dirname(os.path.abspath(__file__)), "algorithm.py"),
                        "/root/algorithm.py")
        .add_local_file(os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints.py"),
                        "/root/checkpoints.py")
        .add_local_file(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data",
                                     "windows.py"), "/root/windows.py")
    )

    @app.function(image=train_image, gpu=gpus("OT_TRAIN_GPU", "L40S"), timeout=TRAIN_TIMEOUT_S, cpu=CPU,
                  memory=MEMORY, volumes=mounts, secrets=_secrets())
    def train(job_id: str, spec: dict, rows: list[dict]):
        import queue
        import sys
        import threading
        import time
        from importlib.metadata import version as pkg_version

        sys.path.insert(0, "/root")
        import checkpoints

        events: queue.Queue = queue.Queue()
        t0 = time.time()
        keep = EventLog(job_id)
        # Triton's compiled kernels and fla's autotune picks (cache_results is on by default) land here, on the
        # volume, so only the first run on a GPU type pays the ~3.5 min compile; vol.commit() at saves persists it
        os.environ.setdefault("TRITON_CACHE_DIR", TRITON_CACHE)
        os.makedirs(TRITON_CACHE, exist_ok=True)
        import importlib.util

        import gpu_train
        import torch
        from transformers.utils.import_utils import is_flash_linear_attention_available

        liger_installed = importlib.util.find_spec("liger_kernel") is not None
        opts = gpu_train.sft_options(spec, liger_installed)
        yield keep({"event": "started", "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                    "versions": {p: pkg_version(p) for p in ("torch", "transformers", "peft", "trl")
                                 + (("liger-kernel",) if liger_installed else ())},
                    # whether linear-attention layers (Qwen3.5's gated DeltaNet) run on fla's kernels or the slow fallback
                    "linear_attention": "fla kernels" if is_flash_linear_attention_available() else "torch fallback (slow)",
                    # what this run trains with, so the job log says it (the next run's speed is measured against it)
                    "sft": {**opts, "windows": "precomputed on CPU" if spec.get("windows") else
                            "in this container" if any("messages" in r for r in rows) else "none (prompt-completion)"}})

        def work() -> None:
            try:
                from datasets import Dataset, load_from_disk
                from peft import LoraConfig
                from transformers import TrainerCallback
                from trl import SFTConfig, SFTTrainer

                extra = spec.get("extra") or {}
                every = checkpoints.plan(extra)

                def note(text: str) -> None:
                    events.put({"event": "log", "note": text})

                held = None
                if spec.get("windows"):  # tokenized and windowed by ``prepare`` before this GPU started
                    where = f"{WINDOWS}/{spec['windows']}"
                    if not os.path.isdir(f"{where}/train"):
                        vol.reload()
                    data = load_from_disk(f"{where}/train")
                    held = load_from_disk(f"{where}/heldout") if os.path.isdir(f"{where}/heldout") else None
                    note(f"{len(data)} training examples{f' and {len(held)} held out' if held else ''}, windowed "
                         "before the GPU started")
                elif any("messages" in r for r in rows):
                    # Agent traces: one example per trace, loss on every assistant turn (not only the last).
                    from transformers import AutoTokenizer

                    tok = AutoTokenizer.from_pretrained(spec["base_model"])
                    train_ex, held_ex = gpu_train.prepare_windows(tok, rows, spec["max_tokens"], note)
                    data = Dataset.from_list(train_ex)
                    held = Dataset.from_list(held_ex) if held_ex else None
                else:
                    train_rows, held_rows = gpu_train.split_heldout(rows)
                    data = Dataset.from_list(train_rows, on_mixed_types="use_json")
                    held = Dataset.from_list(held_rows, on_mixed_types="use_json") if held_rows else None
                # saves on the volume, next to where the adapter lands; the trainer keeps the newest few
                config = SFTConfig(**gpu_train.sft_config_kwargs(spec, _saves_of(job_id), every["keep"],
                                                                 heldout=held is not None,
                                                                 liger_installed=liger_installed))

                def saved(step: int) -> None:
                    vol.commit()
                    events.put({"event": "checkpoint", "step": step, "path": f"{_saves_of(job_id)}/checkpoint-{step}",
                                "seconds": round(time.time() - t0, 1)})

                capped: list[int] = []
                saves = checkpoints.trainer_callback(
                    checkpoints.Cadence(every["every_steps"], every["every_minutes"]),
                    checkpoints.Deadline(TRAIN_TIMEOUT_S, started=t0), on_saved=saved,
                    on_cap=lambda step: (capped.append(step),
                                         events.put({"event": "log", "note": "near the time cap: saving and stopping"})))
                lora = LoraConfig(r=spec["lora_rank"], lora_alpha=2 * spec["lora_rank"], lora_dropout=0.0,
                                  target_modules=gpu_train.lora_targets(extra), task_type="CAUSAL_LM")

                class Report(TrainerCallback):
                    checked = [0.0]

                    def on_step_end(self, args, state, control, **kw):
                        # asked to end early (the budget ran out): stop here and save what was trained
                        if time.time() - self.checked[0] > 10:
                            self.checked[0] = time.time()
                            if keep.stop_requested():
                                control.should_training_stop = True
                                events.put({"event": "log", "note": "asked to stop early: saving the adapter"})

                    def on_log(self, args, state, control, logs=None, **kw):
                        logs = logs or {}
                        if "loss" in logs:
                            events.put({"event": "step", "step": state.global_step, "total": state.max_steps,
                                        "loss": logs["loss"], "seconds": round(time.time() - t0, 1)})
                        if "eval_loss" in logs:  # the held-out rows, at an epoch's end (``eval_strategy="epoch"``)
                            epoch = int(round(state.epoch or 0))
                            events.put({"event": "log", "note": gpu_train.heldout_note(epoch, logs["eval_loss"]),
                                        "epoch": epoch, "heldout_loss": logs["eval_loss"],
                                        "seconds": round(time.time() - t0, 1)})

                trainer = SFTTrainer(model=spec["base_model"], args=config, train_dataset=data, eval_dataset=held,
                                     peft_config=lora, callbacks=[Report(), saves])
                resume = checkpoints.latest(_saves_of(extra["resume_from"])) if extra.get("resume_from") else None
                if resume:
                    events.put({"event": "log", "note": f"resuming from the save at step {resume[0]}"})
                trainer.train(resume_from_checkpoint=resume[1] if resume else None)
                out = f"{ADAPTERS}/{job_id}"
                trainer.save_model(out)
                vol.commit()
                step = trainer.state.global_step
                if capped:
                    events.put({"event": "log", "note": checkpoints.cap_note(step)})
                events.put({"event": "done", "adapter": out, "seconds": round(time.time() - t0, 1),
                            **({"stopped_at_cap": True, "step": step} if capped else {}),
                            **({"resumed_from": resume[0]} if resume else {})})
            except Exception as e:  # noqa: BLE001 - the caller records it
                events.put({"event": "error", "error": f"{type(e).__name__}: {e}{_kept(job_id)}"})

        threading.Thread(target=work, daemon=True).start()
        while True:
            ev = events.get()
            yield keep(ev)
            if ev["event"] in ("done", "error"):
                return

    # Tokenizing and windowing agent traces takes minutes of CPU (7.7 min of a paid H100 on 417 sessions, 2026-12-11),
    # so it runs here, on CPU only, before the GPU starts; the result is kept on the volume under its key, so the
    # same data, tokenizer and windowing code is never tokenized twice. ``train`` reads it with ``spec["windows"]``.
    @app.function(image=train_image, timeout=PREPARE_TIMEOUT_S, cpu=CPU, memory=MEMORY, volumes=mounts,
                  secrets=_secrets())
    def prepare(key: str, spec: dict, rows: list[dict]) -> dict:
        import sys
        import time

        sys.path.insert(0, "/root")
        import gpu_train

        where = f"{WINDOWS}/{key}"
        if os.path.exists(f"{where}/done.json"):
            with open(f"{where}/done.json") as f:
                return {**json.load(f), "cached": True}
        from datasets import Dataset
        from transformers import AutoTokenizer

        t0, notes = time.time(), []
        tok = AutoTokenizer.from_pretrained(spec["base_model"])
        train_ex, held_ex = gpu_train.prepare_windows(tok, rows, int(spec["max_tokens"]), notes.append)
        tmp = f"{where}.tmp-{os.getpid()}-{int(t0)}"
        Dataset.from_list(train_ex).save_to_disk(f"{tmp}/train")
        if held_ex:
            Dataset.from_list(held_ex).save_to_disk(f"{tmp}/heldout")
        info = {"key": key, "train": len(train_ex), "heldout": len(held_ex), "notes": notes,
                "tokens": sum(len(x["input_ids"]) for x in train_ex), "seconds": round(time.time() - t0, 1)}
        with open(f"{tmp}/done.json", "w") as f:
            json.dump(info, f)
        if not os.path.exists(where):
            os.rename(tmp, where)
        else:  # another job with the same key finished first: the same contents
            import shutil

            shutil.rmtree(tmp, ignore_errors=True)
        vol.commit()
        return {**info, "cached": False}

    # Rejection sampling, on-policy distillation and RL: ``gpu_train`` (shipped with ``graders``),
    # sampling with vLLM in the same container, on the serving image's CUDA stack.
    HERE = os.path.dirname(os.path.abspath(__file__))
    loop_image = (
        modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
        .entrypoint([])
        .uv_pip_install(*LOOP_PACKAGES)
        .env({**SAFE_ENV, "VLLM_ENABLE_V1_MULTIPROCESSING": "0"})
        .add_local_file(os.path.join(HERE, "gpu_train.py"), "/root/gpu_train.py")
        .add_local_file(os.path.join(HERE, "algorithm.py"), "/root/algorithm.py")
        .add_local_file(os.path.join(HERE, "checkpoints.py"), "/root/checkpoints.py")
        .add_local_file(os.path.join(os.path.dirname(HERE), "data", "windows.py"), "/root/windows.py")
        .add_local_file(os.path.join(os.path.dirname(os.path.dirname(HERE)), "evals", "graders.py"), "/root/graders.py")
    )

    @app.function(image=loop_image, gpu=gpus("OT_LOOP_GPU", "L40S"), timeout=LOOP_TIMEOUT_S, cpu=CPU,
                  memory=MEMORY, volumes=vllm_mounts, secrets=_secrets())
    def train_loop(job_id: str, spec: dict, rows: list[dict]):
        import queue
        import sys
        import threading
        import time
        from importlib.metadata import version as pkg_version

        sys.path.insert(0, "/root")
        import gpu_train
        import torch

        events: queue.Queue = queue.Queue()
        t0 = time.time()
        keep = EventLog(job_id)
        yield keep({"event": "started", "gpu": torch.cuda.get_device_name(0),
                    "versions": {p: pkg_version(p) for p in ("torch", "transformers", "peft", "vllm")}})

        def work() -> None:
            try:
                out = f"{ADAPTERS}/{job_id}"
                extra = dict(spec.get("extra") or {})
                if extra.get("resume_from"):  # go on from that job's newest save on the volume
                    extra["resume_dir"] = _saves_of(extra["resume_from"])
                summary = gpu_train.run({**spec, "extra": extra}, rows, out, events.put,
                                        gpu_train.grader_fn(extra.get("grader")), should_stop=keep.stop_requested,
                                        time_cap_s=LOOP_TIMEOUT_S - (time.time() - t0),
                                        on_saved=lambda step, path: vol.commit())
                vol.commit()
                events.put({"event": "done", "adapter": out, **summary, "seconds": round(time.time() - t0, 1)})
            except Exception as e:  # noqa: BLE001 - the caller records it
                import traceback

                events.put({"event": "error", "error": f"{type(e).__name__}: {e}{_kept(job_id)}",
                            "trace": traceback.format_exc()[-2000:]})

        threading.Thread(target=work, daemon=True).start()
        while True:
            ev = events.get()
            yield keep(ev)
            if ev["event"] in ("done", "error"):
                return

if MODE == "framework":
    # Another framework's loop (TRL, ART, SkyRL: ``opentrain.recipes.frameworks``): its pinned image, its runner script
    # with OpenTrain's shared files next to it, run as a child process. The runner prints ``OT_EVENT {...}``
    # lines and leaves a PEFT adapter; the framework's own output is passed on as ``out`` lines.
    FW = json.loads(os.environ["OT_FW"])
    app = modal.App(f"opentrain-{FW['name']}")
    fw_image = (modal.Image.from_registry(FW["base"], add_python=FW["python"]) if FW.get("python")
                else modal.Image.from_registry(FW["base"]))
    fw_image = fw_image.entrypoint([]).uv_pip_install(*FW["pip"]).env({**SAFE_ENV, **FW["env"]})
    for _name, _path in FW["files"].items():
        fw_image = fw_image.add_local_file(_path, f"/root/{_name}")

    # the framework loops (RL, OPD, SFT) run as long as OpenTrain's own: the same limit and knob (``caps``)
    @app.function(image=fw_image, gpu=gpus("OT_FW_GPU", "H100"), timeout=LOOP_TIMEOUT_S, cpu=CPU, memory=MEMORY,
                  volumes=vllm_mounts, secrets=_secrets())
    def train(job_id: str, spec: dict, rows: list[dict]):
        import subprocess
        import threading
        import time
        from collections import deque
        from pathlib import Path

        t0 = time.time()
        keep = EventLog(job_id)
        work = Path("/tmp/ot")
        work.mkdir(parents=True, exist_ok=True)
        (work / "spec.json").write_text(json.dumps(spec))
        (work / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
        out = f"{ADAPTERS}/{job_id}"
        stop_file = work / "stop"
        env = {**os.environ, "OT_STOP_FILE": str(stop_file), "PYTHONUNBUFFERED": "1"}
        proc = subprocess.Popen(["python", f"/root/{FW['runner']}", str(work / "spec.json"), str(work / "rows.jsonl"),
                                 out], cwd="/root", env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1)
        yield keep({"event": "started", "gpu": _gpu_name(), "versions": {"framework": FW["name"], "pip": FW["pip"]}})

        def watch_stop() -> None:  # OpenTrain asks the job to end and keep its adapter: tell the runner
            while proc.poll() is None:
                if keep.stop_requested():
                    stop_file.touch()
                    return
                time.sleep(10)

        threading.Thread(target=watch_stop, daemon=True).start()
        tail: deque = deque(maxlen=60)
        summary: dict = {}
        error = None
        for line in proc.stdout:
            line = line.rstrip("\n")
            at = line.find("OT_EVENT ")
            if at < 0:
                tail.append(line)
                yield {"event": "out", "line": line[:1000]}  # the framework's own output: not kept
                continue
            try:
                ev = json.loads(line[at + len("OT_EVENT "):])
            except ValueError:
                continue
            if ev.get("event") == "summary":
                summary = {k: v for k, v in ev.items() if k != "event"}
            elif ev.get("event") == "error":
                error = ev
            else:
                yield keep(ev)
        code = proc.wait()
        if error or code:
            yield keep({"event": "error", "error": (error or {}).get("error") or f"{FW['name']} exited with {code}",
                        "trace": (error or {}).get("trace") or "\n".join(tail)[-2000:]})
            return
        if not Path(out, "adapter_config.json").is_file():
            yield keep({"event": "error", "error": f"{FW['name']} finished without a PEFT adapter in {out}",
                        "trace": "\n".join(tail)[-2000:]})
            return
        vol.commit()
        yield keep({"event": "done", "adapter": out, **summary, "seconds": round(time.time() - t0, 1)})


def _gpu_name() -> str:
    try:
        import subprocess

        return subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                              text=True, timeout=30).stdout.strip().splitlines()[0]
    except Exception:  # noqa: BLE001 - only shown to the user
        return "gpu"


if MODE == "serve":
    BASE = os.environ["OT_SERVE_BASE"]
    ADAPTER_RANKS: dict[str, int] = json.loads(os.environ.get("OT_SERVE_ADAPTERS") or "{}")
    app = modal.App(f"opentrain-serve-{slug(BASE)}")
    serve_image = (
        modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
        .entrypoint([])
        .uv_pip_install(*SERVE_PACKAGES)
        .env({**SAFE_ENV, **_runtime_adapter_env(ADAPTERS), "OT_MODAL_MODE": "serve", "OT_SERVE_BASE": BASE,
              "OT_SERVE_GPU": os.environ.get("OT_SERVE_GPU", "L4"),
              "OT_SERVE_ADAPTERS": json.dumps(ADAPTER_RANKS), "OT_TRANSFORMERS": SERVE_TRANSFORMERS,
              "OT_SERVE_SCALEDOWN": os.environ.get("OT_SERVE_SCALEDOWN", "180"),
              # the whole ``vllm serve`` command, from ``models.serve_command``; base64: Modal writes image env
              # into a Dockerfile ENV line, which strips the backslashes in nested JSON
              "OT_SERVE_CMD_B64": os.environ.get("OT_SERVE_CMD_B64", "")})
    )

    @app.function(image=serve_image, gpu=gpus("OT_SERVE_GPU", "L4"), timeout=24 * 3600, cpu=CPU, memory=MEMORY,
                  scaledown_window=int(os.environ.get("OT_SERVE_SCALEDOWN", "180")), volumes=vllm_mounts,
                  secrets=_secrets())
    @modal.concurrent(max_inputs=64)
    @modal.web_server(port=8000, startup_timeout=20 * 60)
    def serve():
        import subprocess

        cmd = json.loads(base64.b64decode(os.environ.get("OT_SERVE_CMD_B64") or "W10=").decode())
        if not cmd:
            raise RuntimeError("OT_SERVE_CMD_B64 is empty: deploy the server through OpenTrain")
        if os.environ.get("OPENTRAIN_SERVE_KEY"):
            cmd += ["--api-key", os.environ["OPENTRAIN_SERVE_KEY"]]
        os.makedirs(ADAPTERS, exist_ok=True)  # the resolver refuses to start without its folder
        subprocess.Popen(cmd)

        def refresh_adapters() -> None:
            """A container sees the volume as it was when it started: reload it now and then, so a model
            trained while this server is up is found by name like the rest."""
            import time as _time

            while True:
                _time.sleep(ADAPTER_REFRESH_S)
                try:
                    vol.reload()
                except Exception:  # noqa: BLE001 - e.g. a file open mid-load; the next round catches up
                    pass

        import threading

        threading.Thread(target=refresh_adapters, daemon=True).start()


if MODE == "eval":
    app = modal.App("opentrain-eval")
    eval_image = (
        modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
        .entrypoint([])
        .uv_pip_install(*SERVE_PACKAGES)
        # the mode, GPUs and time limit go in the image too, so the container defines the same function (as serve)
        .env({**SAFE_ENV, "VLLM_ENABLE_V1_MULTIPROCESSING": "0", "OT_MODAL_MODE": "eval",
              "OT_EVAL_GPU": os.environ.get("OT_EVAL_GPU", "L4"),
              "OT_EVAL_TIMEOUT_S": os.environ.get("OT_EVAL_TIMEOUT_S", str(3 * 3600))})
        .add_local_file(os.path.join(os.path.dirname(os.path.abspath(__file__)), "batch_gen.py"), "/root/batch_gen.py")
    )

    @app.function(image=eval_image, gpu=gpus("OT_EVAL_GPU", "L4"), cpu=CPU, memory=MEMORY, volumes=vllm_mounts,
                  timeout=int(os.environ.get("OT_EVAL_TIMEOUT_S") or 3 * 3600), secrets=_secrets())
    def generate(spec: dict, conversations: list):
        import sys
        from importlib.metadata import version as pkg_version

        sys.path.insert(0, "/root")
        import batch_gen

        yield {"event": "started", "gpu": _gpu_name(),
               "versions": {p: pkg_version(p) for p in ("vllm", "transformers")}}
        yield from batch_gen.run(spec, conversations)
