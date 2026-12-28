"""The Modal app OpenTrain runs: LoRA training on a Modal GPU, and vLLM serving that scales to zero.

This file is shipped to Modal as it stands, so it imports only the standard library and ``modal``
at the top; the training and serving libraries are imported inside the functions, in the image.
It is configured by environment variables that ``modal_backend`` sets before importing it (and,
for serving, bakes into the image so the container defines the same function):

* training (the default mode): ``OT_TRAIN_GPU`` picks the GPU. ``train`` publishes
  ``started``, then one ``step`` event per logged step (with the loss), a ``checkpoint`` event per
  resumable save (under ``/vol/adapters/<job>/checkpoints``, committed to the volume), then ``done`` with the
  adapter's path on the ``opentrain`` volume, or ``error`` (naming the last save, if any). Near the
  function's time limit a run saves and stops, and ``done`` says ``stopped_at_cap``; ``extra.resume_from``
  (a job id) goes on from that job's newest save. The caller runs it inside
  ``app.run(detach=True)`` and stops the app when it is done or cancelled; if the caller loses its
  connection, the job goes on and the caller follows it through ``EventLog``.
* another framework (``OT_MODAL_MODE=framework``): ``OT_FW`` (JSON, from ``frameworks.remote``) names the
  pinned image, the runner script and the files shipped next to it; ``OT_FW_GPU`` the GPUs. ``train`` records
  the same events as above, including selected log lines from the framework.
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
import time

import modal

MODE = os.environ.get("OT_MODAL_MODE", "train")
VOLUME = "opentrain"
HF_CACHE = "opentrain-hf-cache"
ADAPTERS = "/vol/adapters"
ADAPTER_REFRESH_S = 20


def _runtime_adapter_env(adapters_dir: str) -> dict[str, str]:
    """The vLLM settings that load an adapter by name from ``adapters_dir/<name>`` on its first request (vLLM's
    ``lora_filesystem_resolver``; it checks the adapter's base model against the one served)."""
    return {"VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True", "VLLM_LORA_RESOLVER_CACHE_DIR": adapters_dir}
TRITON_CACHE = "/vol/triton-cache"
# the optional kernel packages built for each image (``fastpath``): one folder per torch, CUDA and Python
FASTPATH = "/vol/fastpath"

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
# The optional kernel packages a model's fast paths run on (flash-linear-attention, causal-conv1d, mamba-ssm, ...)
# are not in these lists: which ones a model wants is read from its modeling code, and each is built once per
# image and installed before the model loads (``fastpath``, ``kernels_ready``).
VLLM = os.environ.get("OT_VLLM", "")
if MODE in ("train", "serve", "eval") and not VLLM:
    raise RuntimeError("OT_VLLM is not set: deploy and run this app through OpenTrain (modal_backend sets it)")
TORCH, TRANSFORMERS = "2.14.0", "5.22.2"
# One run's own versions (extra.packages, checked by ``modal_backend`` with the resolver before it starts): each
# replaces the image's pin of the same package, or adds one. A new model that needs a newer transformers trains
# without a new OpenTrain release.
PACKAGES: list[str] = json.loads(os.environ.get("OT_PACKAGES") or "[]")


def _name(pin: str) -> str:
    return re.split(r"[\[=<>!~ @;]", pin.strip(), maxsplit=1)[0].lower().replace("_", "-")


def with_packages(pins, extra=None) -> tuple[str, ...]:
    """``pins`` with ``extra`` (default: this run's PACKAGES) in place of the same packages, new ones after."""
    extra = PACKAGES if extra is None else extra
    mine = {_name(p): p for p in extra}
    return tuple([mine.pop(_name(p), p) for p in pins] + list(mine.values()))


for _p in PACKAGES:  # what "started" and the kernel cache key report
    if _name(_p) == "transformers" and "==" in _p:
        TRANSFORMERS = _p.split("==", 1)[1].strip()
    elif _name(_p) == "torch" and "==" in _p:
        TORCH = _p.split("==", 1)[1].strip()
# the CUDA torch 2.14.0 is built for on PyPI (its nvidia-*-cu13 wheels): what kernel packages compile against
TORCH_CUDA = "13.0"
SERVE_TRANSFORMERS = os.environ.get("OT_TRANSFORMERS") or TRANSFORMERS  # the setting serve_transformers, else the pin
TRAIN_PACKAGES = (f"torch=={TORCH}", "torchvision==0.29.0", "pillow==13.0.0", f"transformers=={TRANSFORMERS}",
                  "peft==0.22.0", "trl==1.19.0", "datasets==5.2.0", "accelerate==1.16.0")
LOOP_PACKAGES = (f"vllm=={VLLM}", f"transformers=={TRANSFORMERS}", "peft==0.22.0")
TRAIN_PACKAGES, LOOP_PACKAGES = with_packages(TRAIN_PACKAGES), with_packages(LOOP_PACKAGES)  # this run's own pins
SERVE_PACKAGES = (f"vllm=={VLLM}", f"transformers=={SERVE_TRANSFORMERS}")

# The CPU cores and memory (MiB) each function asks for next to its GPU: what ``modal_backend.CPU_RATE`` prices.
CPU, MEMORY = 2.0, 16384
# what ``kernels_ready`` asks for to compile kernel packages (no GPU): ``modal_backend.BUILD_RATE`` prices it
BUILD_CPU, BUILD_MEMORY = 16.0, 32768


def _cap(env: str, default_h: float) -> int:
    """A function's hard time limit in seconds (Modal allows up to 24 h); ``caps`` reads the same knobs."""
    return int(min(24 * 3600, float(os.environ.get(env) or default_h * 3600),
                   float(os.environ.get("OT_BUDGET_SECONDS") or 24 * 3600)))


TRAIN_TIMEOUT_S = _cap("OT_TRAIN_TIMEOUT_S", 6)
LOOP_TIMEOUT_S = _cap("OT_LOOP_TIMEOUT_S", 12)
# The limits as this machine read them, set in the training images: the container imports this file again and
# would otherwise read the defaults, so its own deadline (save and stop before the limit) would not be Modal's
CAP_ENV = {"OT_TRAIN_TIMEOUT_S": str(TRAIN_TIMEOUT_S), "OT_LOOP_TIMEOUT_S": str(LOOP_TIMEOUT_S)}


def _saves_of(job_id: str) -> str:
    return f"{ADAPTERS}/{job_id}/checkpoints"


def _layers(out: str, base: str) -> dict:
    """The saved adapter's layer names against the served checkpoint, renamed when only a module prefix differs
    (``adapter_names.align``); {} when the check cannot run. Never fails the run."""
    try:
        import adapter_names

        r = adapter_names.align(out, base)
    except Exception as e:  # noqa: BLE001 - a check, never a reason to lose the adapter
        r = {"ok": None, "note": f"the adapter's layer names were not checked ({type(e).__name__}: {e})"}
    return {"adapter_layers": r}


def _kept(job_id: str) -> str:
    """What an error should say about the job's last save, so nothing paid for is lost to it."""
    import sys

    sys.path.insert(0, "/root")
    import checkpoints

    found = checkpoints.latest(_saves_of(job_id))
    return f" · {checkpoints.kept_note(found[0], job_id)}" if found else ""


DONE_FILE = "opentrain_done.json"
"""Written next to a job's adapter once it is saved: its ``done`` event. A start of the same job after it (Modal
running the input again) returns it instead of training again."""


def _finished(job_id: str) -> dict | None:
    """The ``done`` event a container of this job already wrote with its adapter, or None."""
    path = f"{ADAPTERS}/{job_id}/{DONE_FILE}"
    try:
        vol.reload()
    except Exception:  # noqa: BLE001 - outside a container, or the volume is busy: read what is mounted
        pass
    try:
        with open(path) as f:
            ev = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(ev, dict) or ev.get("event") != "done" or not os.path.isfile(
            f"{ADAPTERS}/{job_id}/adapter_config.json"):
        return None
    return {**ev, "replayed": True, "note": "this job's adapter was already saved by an earlier container; it is "
                                            "returned as it is, not trained again"}


def _mark_done(job_id: str, ev: dict) -> None:
    """Keep the ``done`` event with the adapter on the volume (``_finished`` reads it)."""
    try:
        with open(f"{ADAPTERS}/{job_id}/{DONE_FILE}", "w") as f:
            json.dump({k: v for k, v in ev.items() if k not in ("remote_start", "remote_at")}, f)
        vol.commit()
    except Exception:  # noqa: BLE001 - the adapter stands without it; a later start would train again
        pass


def _own_save(job_id: str):
    """The newest whole save this job itself left on the volume (an earlier container of it), or None."""
    import sys

    sys.path.insert(0, "/root")
    import checkpoints

    try:
        vol.reload()
    except Exception:  # noqa: BLE001 - read what is mounted
        pass
    return checkpoints.latest(_saves_of(job_id))


def _secrets() -> list[modal.Secret]:
    env = {k: os.environ[k] for k in ("HF_TOKEN", "OPENTRAIN_SERVE_KEY") if os.environ.get(k)}
    return [modal.Secret.from_dict(env)] if env else []


def gpus(env: str, default: str):
    """A GPU, or a JSON list of GPUs Modal tries in order (whichever has capacity first)."""
    v = os.environ.get(env) or default
    return json.loads(v) if v.startswith("[") else v


EVENTS = "opentrain-events"
_TROUBLE = re.compile(r"Traceback|Error|error:|CUDA out of memory|Killed", re.I)  # as frameworks.remote reads it


class EventLog:
    """Every event a training function yields is also kept in a Modal Dict, so a client that lost its
    connection (a laptop's network blip) can follow the job again by polling: the app runs detached."""

    def __init__(self, job_id: str, launch: int = 1):
        self.job_id, self.n, self.launch = job_id, 0, int(launch or 1)
        self.started = time.time()
        self.d = modal.Dict.from_name(EVENTS, create_if_missing=True)
        # Modal runs a function's input again in a new container when the one running it is lost ("Worker
        # disappeared, in-progress inputs will be re-scheduled"): that container goes on after the events the
        # first one wrote, so a follower sees the new start instead of the old events being overwritten.
        # ``launch``: which time OpenTrain started the job (a relaunch on another loop is 2). Starts are counted
        # per launch, so a relaunch is not a Modal restart, and every event says its launch, so a follower of
        # the relaunch never reads the failed launch's events as its own.
        try:
            self.n = int(self.d.get(f"{job_id}/n", 0) or 0)
            key = f"{job_id}/attempts" + (f"/{self.launch}" if self.launch > 1 else "")
            self.attempt = int(self.d.get(key, 0) or 0) + 1
            self.d[key] = self.attempt
        except Exception:  # noqa: BLE001 - offline at start: counted as a first start
            self.attempt = 1

    def restart(self) -> dict | None:
        """The ``restarted`` event when this container is not the job's first start, else None."""
        if self.attempt <= 1:
            return None
        return {"event": "restarted", "attempt": self.attempt,
                "note": f"Modal started this job's function again (start {self.attempt}): the container running it "
                        "before ended without finishing"}

    def __call__(self, ev: dict) -> dict:
        # Never publish an index beyond an unwritten entry. The call also returns its terminal event.
        ev = {**ev, "remote_start": self.started, "remote_at": time.time(), "launch": self.launch}
        for delay in (0, 0.2, 1):
            if delay:
                time.sleep(delay)
            try:
                self.d[f"{self.job_id}/{self.n}"] = ev
                self.d[f"{self.job_id}/n"] = self.n + 1
            except Exception:  # noqa: BLE001 - retry the same index, even after an uncertain acknowledgement
                continue
            self.n += 1
            break
        return ev

    def stop_requested(self) -> bool:
        """OpenTrain asks a job to end early (the person asked it to stop) by setting ``<job>/stop``."""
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
# - DeepGEMM: vLLM uses it for FP8 weights by default and stops at start when the package is missing ("DeepGEMM
#   backend is not available or outdated"; three of six runs, 2026-12-22). Off, vLLM takes its other FP8 kernels.
SAFE_ENV = {"HF_XET_HIGH_PERFORMANCE": "1", "VLLM_USE_FLASHINFER_SAMPLER": "0", "VLLM_USE_DEEP_GEMM": "0",
            "USE_HUB_KERNELS": "0", "HF_HUB_DISABLE_KERNELS": "1", "OT_VLLM": VLLM}


def _fast_kernels(spec: dict, say) -> dict[str, str]:
    """Install the kernel packages the model's fast paths run on (``fastpath``), from the wheels built for
    this image; ``{package: version, or "fallback"}`` for the run's record. Skipped with extra.kernels "off"."""
    if (spec.get("extra") or {}).get("kernels") == "off":
        return {}
    import fastpath

    try:
        vol.reload()  # wheels a build just kept
    except Exception:  # noqa: BLE001 - an open file on the volume blocks a reload; the folder is read anyway
        pass
    try:
        _, sources = fastpath.modeling_sources(spec["base_model"])
        got = fastpath.install(FASTPATH, fastpath.wanted_in(sources), say)
    except Exception as e:  # noqa: BLE001 - the run goes on: the libraries' own fallback still trains
        say(f"could not check the model's kernel packages ({type(e).__name__}: {e}); it runs as transformers loads it")
        return {}
    return {p: v or "fallback" for p, v in got.items()}


if MODE == "train":
    app = modal.App("opentrain-train")
    train_image = (
        modal.Image.debian_slim(python_version="3.12")
        # torchvision and pillow: vision-language bases (Qwen3.5, Gemma 3) load an image processor
        .uv_pip_install(*TRAIN_PACKAGES)
        .env({**SAFE_ENV, **CAP_ENV})
        .add_local_file(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu_train.py"),
                        "/root/gpu_train.py")
        .add_local_file(os.path.join(os.path.dirname(os.path.abspath(__file__)), "algorithm.py"),
                        "/root/algorithm.py")
        .add_local_file(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "defaults.py"),
                        "/root/defaults.py")
        .add_local_file(os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints.py"),
                        "/root/checkpoints.py")
        .add_local_file(os.path.join(os.path.dirname(os.path.abspath(__file__)), "runtime.py"), "/root/runtime.py")
        .add_local_file(os.path.join(os.path.dirname(os.path.abspath(__file__)), "adapter_names.py"),
                        "/root/adapter_names.py")
        .add_local_file(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fastpath.py"),
                        "/root/fastpath.py")
        .add_local_file(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data",
                                     "windows.py"), "/root/windows.py")
    )

    def _train_events(job_id: str, spec: dict, rows: list[dict]):
        import queue
        import sys
        import threading
        import time
        from importlib.metadata import version as pkg_version

        sys.path.insert(0, "/root")
        import checkpoints

        events: queue.Queue = queue.Queue()
        t0 = time.time()
        keep = EventLog(job_id, spec.get("launch") or 1)
        if (prior := _finished(job_id)) is not None:  # an earlier container of this job finished it
            yield keep({"event": "log", "note": prior["note"]})
            yield keep(prior)
            return
        if (restarted := keep.restart()) is not None:
            yield keep(restarted)
        # Triton's compiled kernels and fla's autotune picks (cache_results is on by default) land here, on the
        # volume, so only the first run on a GPU type pays the ~3.5 min compile; vol.commit() at saves persists it
        os.environ.setdefault("TRITON_CACHE_DIR", TRITON_CACHE)
        os.makedirs(TRITON_CACHE, exist_ok=True)
        import runtime
        import torch

        # the kernel packages this model's fast paths run on, from the wheels built for this image, before the
        # model loads; what still falls back, the libraries say themselves (``runtime.Notices``) and the run's
        # measured speed shows what it cost
        fast = _fast_kernels(spec, lambda text: events.put({"event": "notice", "text": text}))
        yield keep({"event": "started", "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                    "versions": {**{p: pkg_version(p) for p in ("torch", "transformers", "peft", "trl")}, **fast},
                    **runtime.memory()})

        def work() -> None:
            try:
                from datasets import Dataset
                from peft import LoraConfig
                from transformers import TrainerCallback
                from trl import SFTConfig, SFTTrainer

                data = Dataset.from_list(rows, on_mixed_types="use_json")
                extra = spec.get("extra") or {}
                every = checkpoints.plan(extra)
                # the micro-batch is how the run executes, the effective batch what it trains with: resolved once,
                # the same way on every path (``runtime.resolve_batch``); "auto" is measured below, after loading
                batch = runtime.resolve_batch(spec["batch_size"], extra.get("device_batch", "auto"))
                if batch["note"]:
                    events.put({"event": "notice", "text": batch["note"]})
                # saves on the volume, next to where the adapter lands; the trainer keeps the newest few
                # warmup_steps under 1 is a ratio of the steps: transformers 5 dropped warmup_ratio
                tune = runtime.tuning(extra, int(spec["lora_rank"]))
                config = SFTConfig(
                    output_dir=_saves_of(job_id), num_train_epochs=spec["epochs"],
                    # 1 until measured: what fits differs by model, vocabulary and length, so "auto" probes the
                    # longest examples once the model is loaded
                    per_device_train_batch_size=batch["device_batch"],
                    gradient_accumulation_steps=batch["accumulation"],
                    include_num_input_tokens_seen="non_padding",  # real tokens, for speed and GPU use
                    learning_rate=spec["learning_rate"],
                    max_length=spec["max_tokens"], bf16=True, logging_steps=1, save_strategy="no",
                    save_total_limit=every["keep"], report_to="none", seed=int(extra.get("seed", 0)),
                    gradient_checkpointing=True,
                    **tune["args"],  # the recipe's warmup, schedule, weight decay, clipping (5% cosine unless set)
                )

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
                from gpu_train import lora_targets

                lora = LoraConfig(r=spec["lora_rank"], lora_alpha=tune["lora_alpha"], lora_dropout=tune["lora_dropout"],
                                  target_modules=lora_targets(extra), task_type="CAUSAL_LM")

                class Report(TrainerCallback):
                    checked = [0.0]
                    asked = [False]

                    def on_step_end(self, args, state, control, **kw):
                        # asked to end early (the person, or their spend limit): stop here and save what was trained
                        if time.time() - self.checked[0] > 10:
                            self.checked[0] = time.time()
                            if keep.stop_requested():
                                self.asked[0] = True
                                control.should_training_stop = True
                                events.put({"event": "log", "note": "asked to stop early: saving the adapter"})

                    def on_log(self, args, state, control, logs=None, **kw):
                        logs = logs or {}
                        if "loss" in logs:
                            if state.global_step >= 3:  # the libraries have said what they had to say at start
                                notices.stop()
                            tokens = logs.get("num_input_tokens_seen", getattr(state, "num_input_tokens_seen", None))
                            events.put({"event": "step", "step": state.global_step, "total": state.max_steps,
                                        "loss": logs["loss"], "seconds": round(time.time() - t0, 1),
                                        **({"tokens": int(tokens)} if tokens else {}), **runtime.memory()})

                import sys

                from transformers import AutoTokenizer

                sys.path.insert(0, "/root")
                from gpu_train import end_with_eos, turn_end_fix, windowed

                tok = AutoTokenizer.from_pretrained(spec["base_model"])

                def said(note: str) -> None:
                    events.put({"event": "log", "note": note})

                # a base model whose turn-end row is untrained (measured from its files: SFTTrainer loads it
                # later) ends its answers' targets on eos, so its rows are tokenized here
                swap = turn_end_fix(tok, said, model_id=spec["base_model"])
                if swap or any("messages" in r for r in rows):
                    # Agent traces: one example per trace, loss on every assistant turn (not only the last).
                    examples = windowed(tok, rows, spec["max_tokens"], said)
                    end_with_eos(examples, swap)
                    data = Dataset.from_list(examples)
                notices = runtime.Notices(lambda text: events.put({"event": "notice", "text": text})).start()
                trainer = SFTTrainer(model=spec["base_model"], args=config, train_dataset=data, peft_config=lora,
                                     callbacks=[Report(), saves])
                steps = runtime.planned_steps(trainer, spec["epochs"], spec["batch_size"])
                # this job's own save first (an earlier container of it was lost), else the job it was asked to go on from
                own = _own_save(job_id)
                resume = own or (checkpoints.latest(_saves_of(extra["resume_from"])) if extra.get("resume_from")
                                 else None)
                if resume:
                    events.put({"event": "log", "note": f"resuming from the save at step {resume[0]}"
                                + (" this job's earlier container left" if own else "")})

                def note(n: str) -> None:
                    events.put({"event": "log", "note": n})

                def said(b: dict) -> None:
                    events.put({"event": "settings", "settings": runtime.settings_of(
                        trainer, b, max_length=spec["max_tokens"], steps_planned=steps or None)})

                if batch["auto"]:
                    # measured, not assumed, by the rule every SFT path shares (runtime.auto_batch): the fastest
                    # micro-batch whose longest examples fit, on this GPU and model, the effective batch unchanged
                    hint = (extra.get("runtime_hint") or {}).get(torch.cuda.get_device_name(0))
                    batch = runtime.auto_batch(trainer, spec["batch_size"], steps, note, hint=hint,
                                               resume=resume[1] if resume else None) or batch
                said(batch)
                runtime.train_fitting(trainer, batch, lambda: trainer.train(
                    resume_from_checkpoint=resume[1] if resume else None), note, said)
                out = f"{ADAPTERS}/{job_id}"
                trainer.save_model(out)
                layers = _layers(out, spec["base_model"])
                vol.commit()
                step = trainer.state.global_step
                if capped:
                    events.put({"event": "log", "note": checkpoints.cap_note(step)})
                done = {"event": "done", "adapter": out, "seconds": round(time.time() - t0, 1),
                        "step": step, "total": int(getattr(trainer.state, "max_steps", 0) or 0),
                        **({"stopped_at_cap": True} if capped else {}),
                        **({"stopped_early": True} if Report.asked[0] else {}),
                        **({"resumed_from": resume[0]} if resume else {}), **layers}
                _mark_done(job_id, done)
                events.put(done)
            except Exception as e:  # noqa: BLE001 - the caller records it
                events.put({"event": "error", "error": f"{type(e).__name__}: {e}{_kept(job_id)}"})

        threading.Thread(target=work, daemon=True).start()
        while True:
            ev = events.get()
            yield keep(ev)
            if ev["event"] in ("done", "error"):
                return

    @app.function(image=train_image, gpu=gpus("OT_TRAIN_GPU", "L40S"), timeout=TRAIN_TIMEOUT_S, cpu=CPU,
                  memory=MEMORY, volumes=mounts, secrets=_secrets())
    def train(job_id: str, spec: dict, rows: list[dict]):
        """Runs to the end on Modal whether or not anyone is connected: spawned, not streamed, so a laptop
        that sleeps or loses its network does not cancel it. Every event is in the job's EventLog."""
        last = None
        for ev in _train_events(job_id, spec, rows):
            last = ev
        return last

    # Rejection sampling, on-policy distillation and RL: ``gpu_train`` (shipped with ``graders``),
    # sampling with vLLM in the same container, on the serving image's CUDA stack.
    HERE = os.path.dirname(os.path.abspath(__file__))
    loop_image = (
        modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
        .entrypoint([])
        .uv_pip_install(*LOOP_PACKAGES)
        .env({**SAFE_ENV, **CAP_ENV, "VLLM_ENABLE_V1_MULTIPROCESSING": "0"})
        .add_local_file(os.path.join(HERE, "gpu_train.py"), "/root/gpu_train.py")
        .add_local_file(os.path.join(HERE, "algorithm.py"), "/root/algorithm.py")
        .add_local_file(os.path.join(os.path.dirname(HERE), "defaults.py"), "/root/defaults.py")
        .add_local_file(os.path.join(HERE, "checkpoints.py"), "/root/checkpoints.py")
        .add_local_file(os.path.join(HERE, "runtime.py"), "/root/runtime.py")
        .add_local_file(os.path.join(HERE, "adapter_names.py"), "/root/adapter_names.py")
        .add_local_file(os.path.join(HERE, "fastpath.py"), "/root/fastpath.py")
        .add_local_file(os.path.join(os.path.dirname(HERE), "data", "windows.py"), "/root/windows.py")
        .add_local_file(os.path.join(os.path.dirname(os.path.dirname(HERE)), "evals", "graders.py"), "/root/graders.py")
    )

    def _train_loop_events(job_id: str, spec: dict, rows: list[dict]):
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
        keep = EventLog(job_id, spec.get("launch") or 1)
        if (prior := _finished(job_id)) is not None:  # an earlier container of this job finished it
            yield keep({"event": "log", "note": prior["note"]})
            yield keep(prior)
            return
        if (restarted := keep.restart()) is not None:
            yield keep(restarted)
        fast = _fast_kernels(spec, lambda text: events.put({"event": "notice", "text": text}))
        yield keep({"event": "started", "gpu": torch.cuda.get_device_name(0),
                    "versions": {**{p: pkg_version(p) for p in ("torch", "transformers", "peft", "vllm")}, **fast}})

        import runtime

        def work() -> None:
            try:
                out = f"{ADAPTERS}/{job_id}"
                extra = dict(spec.get("extra") or {})
                if (own := _own_save(job_id)) is not None:  # an earlier container of this job saved: go on from it
                    extra["resume_dir"] = _saves_of(job_id)
                    events.put({"event": "log", "note": f"resuming from the save at step {own[0]} this job's "
                                                        "earlier container left"})
                elif extra.get("resume_from"):  # go on from that job's newest save on the volume
                    extra["resume_dir"] = _saves_of(extra["resume_from"])
                if extra.get("init_from"):  # start from that job's finished adapter (agent RL's last step)
                    vol.reload()
                    extra["init_dir"] = f"{ADAPTERS}/{extra['init_from']}"
                if extra.get("rollouts_from"):  # distillation: the scored answers that job kept
                    vol.reload()
                    extra["rollouts_dir"] = f"{ADAPTERS}/{extra['rollouts_from']}"
                extra["rollouts_name"] = job_id  # what a later run calls the answers this one keeps
                summary = gpu_train.run({**spec, "extra": extra}, rows, out,
                                        lambda ev: events.put(runtime.enrich(ev)),
                                        gpu_train.grader_fn(extra.get("grader")), should_stop=keep.stop_requested,
                                        time_cap_s=LOOP_TIMEOUT_S - (time.time() - t0),
                                        on_saved=lambda step, path: vol.commit())
                summary = {**summary, **_layers(out, spec["base_model"])}
                vol.commit()
                done = {"event": "done", "adapter": out, **summary, "seconds": round(time.time() - t0, 1)}
                _mark_done(job_id, done)
                events.put(done)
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

    @app.function(image=loop_image, gpu=gpus("OT_LOOP_GPU", "L40S"), timeout=LOOP_TIMEOUT_S, cpu=CPU,
                  memory=MEMORY, volumes=vllm_mounts, secrets=_secrets())
    def train_loop(job_id: str, spec: dict, rows: list[dict]):
        """Runs to the end on Modal whether or not anyone is connected: spawned, not streamed, so a laptop
        that sleeps or loses its network does not cancel it. Every event is in the job's EventLog."""
        last = None
        for ev in _train_loop_events(job_id, spec, rows):
            last = ev
        return last

    # The kernel packages a model's fast paths run on, built once per image on a CPU container that has the CUDA
    # compiler and the training image's exact packages, and kept on the volume (``fastpath``); every GPU run
    # after it installs them in seconds. Runs before the GPU container starts, so no GPU waits on a compile.
    build_image = (
        modal.Image.from_registry(f"nvidia/cuda:{TORCH_CUDA}.0-devel-ubuntu22.04", add_python="3.12")
        .entrypoint([])
        .uv_pip_install(*TRAIN_PACKAGES, "setuptools", "wheel", "ninja", "packaging", "pip")  # fastpath.BUILD_TOOLS
        .env(SAFE_ENV)
        .add_local_file(os.path.join(HERE, "fastpath.py"), "/root/fastpath.py")
    )

    average_image = train_image.add_local_file(os.path.join(HERE, "adapter_average.py"), "/root/adapter_average.py")

    @app.function(image=average_image, cpu=4, memory=16384, timeout=3600, volumes=mounts)
    def average_adapters(jobs: list[str], name: str, max_rank: int) -> dict:
        """The average of finished adapters, kept beside them on the volume (``adapter_average``). No GPU."""
        import sys

        sys.path.insert(0, "/root")
        import adapter_average

        vol.reload()
        made = adapter_average.average([f"{ADAPTERS}/{j}" for j in jobs], f"{ADAPTERS}/{name}", max_rank=max_rank)
        vol.commit()
        return made

    @app.function(image=build_image, cpu=BUILD_CPU, memory=BUILD_MEMORY, timeout=4 * 3600, volumes=mounts, secrets=_secrets())
    def kernels_ready(model: str, refresh: bool = False) -> dict:
        import sys

        sys.path.insert(0, "/root")
        import fastpath

        lines: list[str] = []
        vol.reload()
        kind, sources = fastpath.modeling_sources(model)
        packages = fastpath.wanted_in(sources)
        built = fastpath.build(FASTPATH, packages, lines.append, refresh=refresh) if packages else {}
        vol.commit()
        return {"model_type": kind, "image": fastpath.image_key(), "packages": packages, "built": built,
                "lines": lines}

if MODE == "framework":
    # Another framework's loop (TRL, ART, SkyRL: ``opentrain.recipes.frameworks``): its pinned image, its runner script
    # with OpenTrain's shared files next to it, run as a child process. The runner prints ``OT_EVENT {...}``
    # lines and leaves a PEFT adapter; the framework's own output is passed on as ``out`` lines.
    FW = json.loads(os.environ["OT_FW"])
    app = modal.App(f"opentrain-{FW['name']}")
    fw_image = (modal.Image.from_registry(FW["base"], add_python=FW["python"]) if FW.get("python")
                else modal.Image.from_registry(FW["base"]))
    # the container imports this file again: it must define the same framework app, as serve and eval do
    fw_image = fw_image.entrypoint([]).uv_pip_install(*FW["pip"]).env(
        {**SAFE_ENV, **CAP_ENV, **FW["env"], "OT_MODAL_MODE": "framework", "OT_FW": os.environ["OT_FW"]})
    for _name, _path in FW["files"].items():
        fw_image = fw_image.add_local_file(_path, f"/root/{_name}")

    # the framework loops (RL, OPD, SFT) run as long as OpenTrain's own: the same limit and knob (``caps``)
    def _train_events(job_id: str, spec: dict, rows: list[dict]):
        import subprocess
        import threading
        import time
        from collections import deque
        from pathlib import Path

        t0 = time.time()
        keep = EventLog(job_id, spec.get("launch") or 1)
        if (prior := _finished(job_id)) is not None:  # an earlier container of this job finished it
            yield keep({"event": "log", "note": prior["note"]})
            yield keep(prior)
            return
        if (restarted := keep.restart()) is not None:
            yield keep(restarted)
        work = Path("/tmp/ot")
        work.mkdir(parents=True, exist_ok=True)
        (work / "spec.json").write_text(json.dumps(spec))
        (work / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
        out = f"{ADAPTERS}/{job_id}"
        stop_file = work / "stop"
        # Triton's compiled kernels (a framework's own and the fast-path packages') on the volume, as OpenTrain's
        # own runs keep them: only the first run on a GPU type and versions pays the compile; committed at the end
        os.makedirs(TRITON_CACHE, exist_ok=True)
        env = {"TRITON_CACHE_DIR": TRITON_CACHE, **os.environ, "OT_STOP_FILE": str(stop_file), "PYTHONUNBUFFERED": "1"}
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
                if _TROUBLE.search(line):  # what the client logs of a framework's own output: kept, so a client
                    yield keep({"event": "log", "note": f"{FW['name']}: {line.strip()[:400]}"})  # that follows sees it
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
                if ev.get("event") == "checkpoint":  # the runner saved on the volume: keep it past a crash
                    vol.commit()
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
        done = {"event": "done", "adapter": out, **summary, "seconds": round(time.time() - t0, 1)}
        _mark_done(job_id, done)
        yield keep(done)

    @app.function(image=fw_image, gpu=gpus("OT_FW_GPU", "H100"), timeout=LOOP_TIMEOUT_S, cpu=CPU, memory=MEMORY,
                  volumes=vllm_mounts, secrets=_secrets())
    def train(job_id: str, spec: dict, rows: list[dict]):
        """Runs to the end on Modal whether or not anyone is connected: spawned, not streamed, so a laptop
        that sleeps or loses its network does not cancel it. Every event is in the job's EventLog."""
        last = None
        for ev in _train_events(job_id, spec, rows):
            last = ev
        return last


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
    app = modal.App(os.environ.get("OT_SERVE_APP_NAME") or f"opentrain-serve-{slug(BASE)}")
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
        proc = subprocess.Popen(cmd)

        def up() -> bool:
            import urllib.request

            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5) as r:
                    return r.status == 200
            except Exception:  # noqa: BLE001 - not listening yet
                return False

        def refresh_adapters() -> None:
            """A container sees the volume as it was when it started: reload it now and then, so a model
            trained while this server is up is found by name like the rest. Not before vLLM is up: a reload
            remounts the volume, and vLLM checks the adapters folder while it starts (it refused to start when a
            reload landed then). A vLLM that exits ends the container, so Modal starts a new one, not a
            container that holds the port open with no server behind it until the startup timeout."""
            import time as _time

            while not up():
                if proc.poll() is not None:
                    print(f"vLLM exited with code {proc.returncode} while starting; ending this container", flush=True)
                    os._exit(1)
                _time.sleep(2)
            while True:
                _time.sleep(ADAPTER_REFRESH_S)
                if proc.poll() is not None:
                    print(f"vLLM exited with code {proc.returncode}; ending this container", flush=True)
                    os._exit(1)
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
