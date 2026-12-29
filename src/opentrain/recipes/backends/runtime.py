"""How a training run executes, measured on the GPU, for any model: the settings it actually ran with, what it
used of the GPU, and what the libraries said about themselves while it started.

Shipped to the GPU as it stands, next to ``gpu_train.py`` (OpenTrain's own images and every framework runner),
so it imports only the standard library at the top; torch is imported inside the functions that need it.

Nothing here knows a model, a task or a library's particular fast path. It reports numbers and the libraries'
own warnings; the agent reads them and decides. The one choice it makes itself is *how* to execute a run the
agent asked for (the micro-batch), never *what* the run is: the effective batch, the data, the learning rate and
the method stay as asked (``resolve_batch``, ``pick_device_batch``).
"""

from __future__ import annotations

import logging
import re
import warnings
from collections.abc import Callable
from typing import Any

# ------------------------------------------------------------------ batch: asked, resolved


def divisors(n: int) -> list[int]:
    return [d for d in range(1, max(1, n) + 1) if n % d == 0]


def resolve_batch(effective: int, device_batch: Any = None, devices: int = 1) -> dict[str, Any]:
    """The micro-batch and accumulation that give exactly ``effective`` rows per optimizer step.

    ``device_batch``: a number the agent or the person asked for (pinned), ``"auto"`` (the runtime picks from
    measurement, see ``pick_device_batch``) or None (1). A pinned number that does not divide the batch per
    device is lowered to the largest divisor below it, and the result says so: the effective batch is what the
    run trains with, the micro-batch only how it is executed. Returns ``{asked, device_batch, accumulation,
    effective, auto, exact, note}``.

    The effective batch is exact whenever it splits evenly over ``devices`` (always on one device, which is every
    path OpenTrain runs today). When it does not (7 over 2, or fewer rows than devices), ``exact`` is False, the
    ``effective`` returned is the one that will run, and ``note`` says so, before any training starts."""
    effective = max(1, int(effective or 1))
    devices = max(1, int(devices or 1))
    per_device = max(1, effective // devices)
    auto = isinstance(device_batch, str) and device_batch.strip().lower() == "auto"
    asked = None if auto or device_batch in (None, "") else int(device_batch)
    want = 1 if asked is None else max(1, asked)
    ok = [d for d in divisors(per_device) if d <= want] or [1]
    db = ok[-1]
    note = None
    if effective % devices:
        note = (f"effective batch {effective} does not split evenly over {devices} devices: it runs at "
                f"{per_device * devices} rows per step; a multiple of {devices} keeps it exact")
    elif asked is not None and db != asked:
        note = (f"device_batch {asked} does not divide the batch of {per_device} per device, so it runs at {db} "
                f"with accumulation {per_device // db} (effective batch stays {effective}); divisors: "
                + ", ".join(map(str, divisors(per_device))))
    return {"asked": "auto" if auto else asked, "device_batch": db, "accumulation": per_device // db,
            "effective": db * (per_device // db) * devices, "auto": auto,
            "exact": db * (per_device // db) * devices == effective, "note": note}


# ------------------------------------------------------------------ memory


def memory() -> dict[str, float]:
    """``{peak_memory_gb, memory_gb}`` on this process's GPU (peak since the last reset), or {} without CUDA."""
    try:
        import torch

        if not torch.cuda.is_available():
            return {}
        total = torch.cuda.get_device_properties(0).total_memory
        return {"peak_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                "memory_gb": round(total / 2**30, 1)}
    except Exception:  # noqa: BLE001 - a measurement, never a reason to fail the run
        return {}


def device_name() -> str | None:
    """This process's GPU name (what measured hints are keyed by), or None without CUDA."""
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        return None


def enrich(ev: dict[str, Any]) -> dict[str, Any]:
    """A step event with this GPU's memory added (for loops that do not report it themselves)."""
    if ev.get("event") == "step" and "peak_memory_gb" not in ev:
        return {**ev, **memory()}
    return ev


# ------------------------------------------------------------------ what the libraries said

_NOISE = re.compile(r"^\s*$|it/s\]|s/it\]|%\|")


class Notices:
    """Warnings the libraries log or raise while a run starts (model load, the first steps), each once.

    Every library's own words, unfiltered by name: a kernel falling back to a slower path, a missing optional
    package, a setting ignored. The agent reads them next to the run's measured speed. ``stop()`` ends the
    capture; ``max_n`` caps how many are kept."""

    def __init__(self, emit: Callable[[str], None], max_n: int = 20):
        self.emit, self.max_n, self.seen = emit, max_n, set()
        self._handler: logging.Handler | None = None
        self._old_show = None

    def add(self, text: str) -> None:
        text = " ".join(str(text).split())[:400]
        if not text or _NOISE.search(text) or text in self.seen or len(self.seen) >= self.max_n:
            return
        self.seen.add(text)
        try:
            self.emit(text)
        except Exception:  # noqa: BLE001 - never break the run for a notice
            pass

    def start(self) -> Notices:
        outer = self

        class Handler(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                if record.levelno >= logging.WARNING:
                    outer.add(f"{record.name}: {record.getMessage()}")

        self._handler = Handler(level=logging.WARNING)
        logging.getLogger().addHandler(self._handler)
        for name in list(logging.Logger.manager.loggerDict) + ["transformers", "torch", "peft", "trl", "accelerate"]:
            lg = logging.getLogger(name)
            if not lg.propagate and self._handler not in lg.handlers:  # libraries with their own handler
                lg.addHandler(self._handler)
        self._old_show = warnings.showwarning

        def show(message, category, filename, lineno, file=None, line=None):
            outer.add(f"{category.__name__}: {message}")
            if self._old_show:
                self._old_show(message, category, filename, lineno, file, line)

        warnings.showwarning = show
        return self

    def stop(self) -> None:
        if self._handler:
            for lg in [logging.getLogger(), *(logging.getLogger(n) for n in logging.Logger.manager.loggerDict)]:
                if self._handler in getattr(lg, "handlers", []):
                    lg.removeHandler(self._handler)
            self._handler = None
        if self._old_show is not None:
            warnings.showwarning = self._old_show
            self._old_show = None


# ------------------------------------------------------------------ the micro-batch, measured

HEADROOM = 0.8
"""The share of GPU memory the worst-case batch may reach, counting the optimizer's state the probe never
allocates (``OPTIMIZER_BYTES``): fragmentation and activations it did not see need the rest."""

PROBE_MIN_STEPS = 50
"""Runs shorter than this many optimizer steps are not worth a full probe: they keep a micro-batch an earlier run
measured (checked once on this run's longest examples) or 1."""

OPTIMIZER_BYTES = 8
"""Memory per trainable parameter the first optimizer update adds and a forward and backward never shows, for an
optimizer this does not recognise: Adam's two fp32 moments, the common case and the safe side. Counted against the
headroom so a micro-batch that fits the probe also fits the update (``optimizer_bytes`` reads the run's own)."""


def optimizer_bytes(optim: Any) -> float:
    """State bytes per trainable parameter for the trainer's optimizer setting (its name): 8-bit Adam keeps two
    bytes, SGD with momentum and Adafactor about four, plain SGD none; anything else counts as Adam in fp32."""
    name = str(getattr(optim, "value", optim) or "").lower()
    if "8bit" in name or "8_bit" in name:
        return 2.0
    if name.startswith("sgd"):
        return 4.0
    if "adafactor" in name:
        return 4.0
    return float(OPTIMIZER_BYTES)

PROBE_REPEATS = 2
"""Timed passes per candidate after one untimed warm-up (first-use kernels and allocator growth would otherwise
make the smallest candidate look slow); the median is kept."""


def _free() -> None:
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def pick_device_batch(step_fn: Callable[[int], float], candidates: list[int], log: Callable[[str], None],
                      headroom: float = HEADROOM, reserve_bytes: float = 0.0,
                      repeats: int = PROBE_REPEATS) -> tuple[int | None, list[dict[str, Any]]]:
    """The fastest micro-batch among ``candidates`` (ascending) whose worst-case forward and backward, plus
    ``reserve_bytes`` (the optimizer's state, which no forward and backward allocates), stays under ``headroom``
    of GPU memory. ``step_fn(b)`` runs one forward and backward on the ``b`` longest examples, leaves no
    gradients behind (even when it fails) and returns the tokens it processed. The first candidate gets one
    untimed warm-up pass; each is then timed ``repeats`` times and the median kept. Stops at the first candidate
    that runs out of memory or goes past the headroom. Returns ``(choice or None, trials)``; None when nothing
    could be measured (no CUDA, or the first candidate failed), so the caller keeps its default."""
    import statistics
    import time

    import torch

    if not torch.cuda.is_available():
        return None, []
    total = torch.cuda.get_device_properties(0).total_memory
    trials: list[dict[str, Any]] = []
    warmed = False
    for b in candidates:
        _free()
        torch.cuda.reset_peak_memory_stats()
        try:
            if not warmed:
                step_fn(b)
                warmed = True
            times, tokens = [], 0.0
            for _ in range(max(1, repeats)):
                torch.cuda.synchronize()
                t = time.time()
                tokens = step_fn(b)
                torch.cuda.synchronize()
                times.append(max(time.time() - t, 1e-6))
            dt = statistics.median(times)
        except torch.OutOfMemoryError:
            trials.append({"device_batch": b, "oom": True})
            break
        except Exception as exc:  # noqa: BLE001 - a probe that cannot run leaves the default
            log(f"micro-batch probe stopped at {b}: {type(exc).__name__}: {str(exc)[:200]}")
            break
        finally:
            _free()
        peak = (torch.cuda.max_memory_allocated() + reserve_bytes) / total
        trials.append({"device_batch": b, "tokens_per_s": round(tokens / dt), "memory_share": round(peak, 3)})
        if peak > headroom:
            break
    fits = [t for t in trials if not t.get("oom") and t["memory_share"] <= headroom]
    _free()
    torch.cuda.reset_peak_memory_stats()
    if not fits:
        return None, trials
    return max(fits, key=lambda t: t["tokens_per_s"])["device_batch"], trials


def params(model: Any) -> tuple[int, int] | None:
    """(trainable, total) parameters of a model, or None when it cannot tell."""
    try:
        ps = list(model.parameters())
        return sum(p.numel() for p in ps if p.requires_grad), sum(p.numel() for p in ps)
    except Exception:  # noqa: BLE001
        return None


def _trainable_bytes(model: Any, optim: Any = None) -> float:
    n = params(model)
    return float(n[0]) * optimizer_bytes(optim) if n else 0.0


def probe_trainer(trainer: Any, effective: int, log: Callable[[str], None], hint: int | None = None,
                  full: bool = True) -> dict[str, Any] | None:
    """Pick a Hugging Face ``Trainer``'s micro-batch by measuring it on this run's longest examples, then set it,
    keeping the effective batch.

    ``hint``: a micro-batch an earlier run measured (or the checkpoint a resume continues from). It is checked
    first, on this run's own longest examples with the optimizer's state counted: kept when it fits, and when it
    does not, the smaller divisors are probed (``full``) or the trainer's own setting stays. Without a hint every
    divisor is probed when ``full``. Returns the resolved batch with its trials and the seconds the probe took,
    or None when the trainer's own setting stays."""
    import time

    t0 = time.time()
    cands = divisors(effective)
    if not full and not (hint and hint in cands):
        return None  # nothing to check: the trainer's own setting stays, and the model is not touched
    data = trainer.train_dataset
    if data is None or not len(data) or "input_ids" not in getattr(data, "column_names", []):
        log("micro-batch not measured: the training set has no tokenized rows to probe; it keeps its setting")
        return None
    lengths = [len(x) for x in data["input_ids"]]
    longest = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    model = trainer.model
    if getattr(trainer.args, "gradient_checkpointing", False) and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=getattr(
            trainer.args, "gradient_checkpointing_kwargs", None) or {"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.train()
    reserve = _trainable_bytes(model, getattr(trainer.args, "optim", None))

    def step(b: int) -> float:
        out = batch = None
        try:
            batch = trainer.data_collator([data[i] for i in longest[:b]])
            batch = {k: v.to(model.device) for k, v in batch.items() if hasattr(v, "to")}
            out = model(**batch)
            out.loss.backward()
            mask = batch.get("attention_mask")
            return float(mask.sum()) if mask is not None else float(batch["input_ids"].numel())
        finally:  # a failed pass leaves no gradients or activations behind for the next one, or for training
            model.zero_grad(set_to_none=True)
            del out, batch

    trials: list[dict[str, Any]] = []
    choice = None
    if hint and hint in cands:
        ok, tried = pick_device_batch(step, [hint], log, reserve_bytes=reserve, repeats=1)
        trials += [{**t, "from": "an earlier measurement, checked on this run"} for t in tried]
        if ok:
            choice = hint
        else:
            log(f"micro-batch {hint} measured earlier does not fit this run's longest examples "
                f"({max(lengths)} tokens): probing smaller" if full else
                f"micro-batch {hint} measured earlier does not fit this run's longest examples: keeping the default")
            cands = [c for c in cands if c < hint]
    if choice is None:
        if not full or not cands:
            return None
        choice, tried = pick_device_batch(step, cands, log, reserve_bytes=reserve)
        trials += tried
        if choice is None:
            return None
    r = resolve_batch(effective, choice)
    set_batch(trainer, r)
    return {**r, "asked": "auto", "trials": trials, "probe_seconds": round(time.time() - t0, 1),
            "longest_tokens": max(lengths)}


def set_batch(trainer: Any, r: dict[str, Any]) -> None:
    args = trainer.args
    args.per_device_train_batch_size = r["device_batch"]
    args.gradient_accumulation_steps = r["accumulation"]
    trainer._train_batch_size = args.train_batch_size


def checkpoint_batch(path: str | None) -> int | None:
    """The micro-batch a checkpoint was trained with (its ``trainer_state.json``), for a resume to continue at."""
    import json
    import os

    try:
        with open(os.path.join(path or "", "trainer_state.json")) as f:
            v = json.load(f).get("train_batch_size")
        return int(v) if v else None
    except (OSError, ValueError, TypeError):
        return None


def auto_batch(trainer: Any, effective: int, steps: int, log: Callable[[str], None], hint: int | None = None,
               resume: str | None = None) -> dict[str, Any] | None:
    """The one rule every SFT path (OpenTrain's own, TRL) follows for ``device_batch="auto"``, any model:

    - a resume continues at the micro-batch its checkpoint was trained with, checked on this run;
    - a run of ``PROBE_MIN_STEPS`` steps or more probes every divisor, an earlier measurement (``hint``) first;
    - a shorter run checks only the earlier measurement, once, and otherwise keeps 1.

    Returns the resolved batch, or None when the trainer's own setting stays. Never fails the run."""
    try:
        if resume:
            return probe_trainer(trainer, effective, log, hint=checkpoint_batch(resume), full=False)
        return probe_trainer(trainer, effective, log, hint=hint, full=steps >= PROBE_MIN_STEPS)
    except Exception as exc:  # noqa: BLE001 - the probe is an optimization: keep the default
        log(f"micro-batch probe skipped: {type(exc).__name__}: {str(exc)[:200]}")
        return None


def train_fitting(trainer: Any, batch: dict[str, Any], train: Callable[[], Any], log: Callable[[str], None],
                  on_change: Callable[[dict[str, Any]], None] | None = None) -> Any:
    """``train()``, and when the run's first optimizer update runs out of memory on a micro-batch the runtime
    chose (``batch["auto"]``), again from a clean state with the next smaller divisor: same effective batch,
    same data, nothing trained lost (no update had finished). A micro-batch the agent or the person pinned is
    theirs: its out-of-memory error stands, with what to try in the log. ``on_change`` gets each new batch."""
    try:
        import torch
    except ImportError:  # no GPU stack here (a test, a CPU run): nothing to fit
        return train()
    while True:
        try:
            return train()
        except torch.OutOfMemoryError:
            db = int(getattr(trainer.args, "per_device_train_batch_size", 1) or 1)
            step = int(getattr(getattr(trainer, "state", None), "global_step", 0) or 0)
            smaller = [d for d in divisors(batch["effective"]) if d < db]
            if not batch.get("auto") or step > 0 or not smaller:
                if not batch.get("auto") and smaller:
                    log(f"out of memory at the pinned micro-batch {db}: a smaller device_batch (divisors: "
                        + ", ".join(map(str, smaller)) + ") keeps the same effective batch")
                raise
            log(f"out of memory in the first optimizer update at micro-batch {db}: retrying at {smaller[-1]} "
                f"(effective batch stays {batch['effective']})")
            trainer.optimizer = trainer.lr_scheduler = None
            trainer.model_wrapped = trainer.model
            trainer.model.zero_grad(set_to_none=True)
            _free()
            batch = {**resolve_batch(batch["effective"], smaller[-1]), "asked": "auto", "auto": True,
                     "trials": batch.get("trials"), "retried_from": db}
            set_batch(trainer, batch)
            if on_change:
                on_change(batch)


# ------------------------------------------------------------------ the server's side: one record per job

RECENT = 12
"""Step readings kept for the current rate: recent enough to follow a change, enough to smooth noise."""


def fold(rt: dict[str, Any], ev: dict[str, Any], **facts: Any) -> dict[str, Any]:
    """A job's ``runtime`` record with one worker event folded in. ``started`` gives the device and versions,
    ``settings`` what the run executes with, ``notice`` a library's warning, ``step`` the clock: worker seconds,
    steps and real tokens, which time the run better than a poll can. ``facts`` (gpu, usd_per_hour) are the
    server's own. Unknown fields stay absent."""
    rt = {**rt, **{k: v for k, v in facts.items() if v is not None}}
    kind = ev.get("event")
    if kind == "started":
        rt.update({k: ev[k] for k in ("versions", "memory_gb") if ev.get(k) is not None})
        rt["device"] = ev.get("gpu")
    elif kind == "settings":
        rt["settings"] = dict(ev.get("settings") or {})
    elif kind == "notice":
        seen = list(rt.get("notices") or [])
        text = str(ev.get("text") or "")[:400]
        if text and text not in seen and len(seen) < 20:
            rt["notices"] = seen + [text]
    elif ev.get("match"):  # distillation: how close the student and its teacher were before training
        rt["match"] = dict(ev["match"])
    elif kind == "step" and isinstance(ev.get("step"), (int, float)):
        point = [float(ev.get("seconds") or 0.0), int(ev["step"]),
                 int(ev["tokens"]) if isinstance(ev.get("tokens"), (int, float)) else None]
        clock = dict(rt.get("clock") or {})
        last = clock.get("last")
        if last and point[0] < last[0]:  # the worker's seconds went back: a new container's clock (a restart)
            # what the earlier containers measured is kept apart (``before``: their own seconds, steps, tokens), so
            # no rate mixes two clocks, and the time between containers is never counted as steps
            first, done = clock.get("first") or last, clock.get("before") or [0.0, 0, 0]
            toks = last[2] - first[2] if last[2] is not None and first[2] is not None else 0
            clock.update(before=[round(done[0] + last[0] - first[0], 1), done[1] + last[1] - first[1], done[2] + toks],
                         first=None, recent=[])
        recent = [p for p in (clock.get("recent") or []) if p[1] < point[1]][-(RECENT - 1):] + [point]
        clock.update(first=clock.get("first") or point, last=point, recent=recent, total=int(ev.get("total") or 0))
        rt["clock"] = clock
        for k in ("peak_memory_gb", "memory_gb"):
            if isinstance(ev.get(k), (int, float)):
                rt[k] = max(float(ev[k]), float(rt.get(k) or 0)) if k == "peak_memory_gb" else float(ev[k])
    return rt


def planned_steps(trainer: Any, epochs: int, effective: int) -> int:
    """Optimizer steps a Hugging Face trainer's run will take, from its training set (0 when it cannot tell)."""
    data = getattr(trainer, "train_dataset", None)
    try:
        return len(data) * int(epochs) // max(1, int(effective)) if data is not None else 0
    except TypeError:  # an iterable dataset has no length
        return 0


def settings_of(trainer: Any, batch: dict[str, Any], **more: Any) -> dict[str, Any]:
    """What a Hugging Face trainer will execute with, read from the trainer itself (so it is what ran, not what
    was meant), next to what was asked for the micro-batch and any probe trials."""
    args = getattr(trainer, "args", None)
    db = getattr(args, "per_device_train_batch_size", None)
    acc = getattr(args, "gradient_accumulation_steps", None)
    out = {"device_batch": db, "accumulation": acc,
           "effective": db * acc if isinstance(db, int) and isinstance(acc, int) else None,
           "device_batch_asked": batch.get("asked"), "trials": batch.get("trials"),
           **{k: batch[k] for k in ("probe_seconds", "longest_tokens", "retried_from", "note") if batch.get(k)},
           "gradient_checkpointing": getattr(args, "gradient_checkpointing", None),
           "packing": getattr(args, "packing", None), "optim": str(getattr(getattr(args, "optim", None), "value",
                                                                            getattr(args, "optim", None)) or "") or None,
           **dict(zip(("trainable_params", "total_params"), params(getattr(trainer, "model", None)) or ())), **more}
    return {k: v for k, v in out.items() if v is not None}


# ------------------------------------------------------------------ the recipe's optimizer and LoRA settings

TUNING = ("lora_alpha", "lora_dropout", "warmup", "lr_scheduler", "weight_decay", "max_grad_norm", "optim")
"""Settings a recipe may give beyond the core ones (learning rate, epochs, rank, batch, length), which every
Hugging Face loop OpenTrain runs on a GPU applies (``tuning``), under these names. One left out keeps the loop's
own default."""

NUMERIC_TUNING = ("lora_alpha", "lora_dropout", "warmup", "weight_decay", "max_grad_norm")


def tuning_problem(key: str, value: Any) -> str | None:
    """Why the loops cannot take ``value`` for tuning setting ``key`` (None when they can): checked before a job
    starts, so a value such as "3%" is named back instead of failing on the GPU after its start is paid for. A
    schedule name is checked against transformers' own list when transformers is installed here."""
    if value in (None, ""):
        return None
    if key in NUMERIC_TUNING:
        if isinstance(value, bool):
            return f"{key} is a number"
        try:
            x = float(value)
        except (TypeError, ValueError):
            return f"{key} is a number (got {value!r})"
        return f"{key} cannot be negative" if x < 0 else None
    if key == "lr_scheduler":
        try:
            from transformers import SchedulerType
        except Exception:  # noqa: BLE001 - not installed here: the GPU checks it
            return None
        names = [s.value for s in SchedulerType]
        return None if str(value) in names else f"lr_scheduler is one of transformers' names: {', '.join(names)}"
    return None


def tuning(extra: dict[str, Any] | None, rank: int, *, weight_decay: float = 0.0,
           optim: str | None = None) -> dict[str, Any]:
    """The recipe's tuning settings as a loop applies them, each one it did not set at the loop's default:
    ``lora_alpha`` (2 x rank), ``lora_dropout`` (0), and ``args`` for the trainer's config: warmup (5% of the
    steps; under 1 a share of the steps, else a number of steps), the learning-rate schedule (cosine; any name
    transformers takes, such as linear or constant_with_warmup), ``weight_decay`` and ``optim`` (the loop's own),
    and ``max_grad_norm`` only when set (the trainer's default otherwise). ``set``: only the arguments the recipe
    itself gave, for a loop whose other defaults are its own (RL and distillation)."""
    e = dict(extra or {})
    warm = float(e["warmup"]) if e.get("warmup") not in (None, "") else 0.05
    args: dict[str, Any] = {"warmup_steps": warm if warm < 1 else int(warm),
                            "lr_scheduler_type": str(e.get("lr_scheduler") or "cosine"),
                            "weight_decay": float(e["weight_decay"]) if e.get("weight_decay") not in (None, "")
                            else float(weight_decay)}
    if e.get("max_grad_norm") not in (None, ""):
        args["max_grad_norm"] = float(e["max_grad_norm"])
    if e.get("optim") or optim:
        args["optim"] = str(e.get("optim") or optim)
    alpha = float(e["lora_alpha"]) if e.get("lora_alpha") not in (None, "") else 2.0 * int(rank)
    given = [k for k in TUNING if e.get(k) not in (None, "")]
    return {"lora_alpha": int(alpha) if alpha == int(alpha) else alpha,
            "lora_dropout": float(e.get("lora_dropout") or 0.0), "args": args,
            "set": {a: v for a, v in args.items() if TUNING_ARG.get(a) in given}}


TUNING_ARG = {"warmup_steps": "warmup", "lr_scheduler_type": "lr_scheduler", "weight_decay": "weight_decay",
              "max_grad_norm": "max_grad_norm", "optim": "optim"}
"""Each trainer-config argument ``tuning`` gives, to the recipe setting it comes from."""
