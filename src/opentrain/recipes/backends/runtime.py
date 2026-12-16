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
    effective, auto, note}``."""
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
        note = (f"effective batch {effective} does not split evenly over {devices} devices: "
                f"{per_device * devices} rows per step")
    elif asked is not None and db != asked:
        note = (f"device_batch {asked} does not divide the batch of {per_device} per device, so it runs at {db} "
                f"with accumulation {per_device // db} (effective batch stays {effective}); divisors: "
                + ", ".join(map(str, divisors(per_device))))
    return {"asked": "auto" if auto else asked, "device_batch": db, "accumulation": per_device // db,
            "effective": db * (per_device // db) * devices, "auto": auto, "note": note}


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
"""The share of GPU memory the worst-case batch may reach: the optimizer's state and fragmentation need the rest."""

PROBE_MIN_STEPS = 50
"""Runs shorter than this many optimizer steps are not worth a probe: they keep the default micro-batch."""


def pick_device_batch(step_fn: Callable[[int], float], candidates: list[int], log: Callable[[str], None],
                      headroom: float = HEADROOM) -> tuple[int | None, list[dict[str, Any]]]:
    """The fastest micro-batch among ``candidates`` (ascending) whose worst-case forward and backward stays under
    ``headroom`` of GPU memory. ``step_fn(b)`` runs one forward and backward on the ``b`` longest examples and
    returns the tokens it processed (no optimizer step: training state is untouched). Stops at the first
    candidate that runs out of memory or goes past the headroom. Returns ``(choice or None, trials)``; None when
    nothing could be measured (no CUDA, or the first candidate failed), so the caller keeps its default."""
    import time

    import torch

    if not torch.cuda.is_available():
        return None, []
    total = torch.cuda.get_device_properties(0).total_memory
    trials: list[dict[str, Any]] = []
    for b in candidates:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            torch.cuda.synchronize()
            t = time.time()
            tokens = step_fn(b)
            torch.cuda.synchronize()
            dt = max(time.time() - t, 1e-6)
        except torch.OutOfMemoryError:
            trials.append({"device_batch": b, "oom": True})
            torch.cuda.empty_cache()
            break
        except Exception as exc:  # noqa: BLE001 - a probe that cannot run leaves the default
            log(f"micro-batch probe stopped at {b}: {type(exc).__name__}: {str(exc)[:200]}")
            break
        peak = torch.cuda.max_memory_allocated() / total
        trials.append({"device_batch": b, "tokens_per_s": round(tokens / dt), "memory_share": round(peak, 3)})
        if peak > headroom:
            break
    fits = [t for t in trials if not t.get("oom") and t["memory_share"] <= headroom]
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    if not fits:
        return None, trials
    return max(fits, key=lambda t: t["tokens_per_s"])["device_batch"], trials


def probe_trainer(trainer: Any, effective: int, log: Callable[[str], None],
                  hint: int | None = None) -> dict[str, Any] | None:
    """Pick a Hugging Face ``Trainer``'s micro-batch by measuring it, then set it, keeping the effective batch.

    ``hint``: a micro-batch measured on an earlier run of the same model on the same GPU; it is used as is
    (no probe). Otherwise every divisor of ``effective`` is tried on the longest examples of the training set.
    Returns the resolved batch with its trials, or None when the trainer's own setting stays (it could not be
    measured)."""
    cands = divisors(effective)
    if hint and hint in cands:
        choice, trials = hint, [{"device_batch": hint, "from": "an earlier run of this model on this GPU"}]
    else:
        data = trainer.train_dataset
        if data is None or not len(data):
            return None
        lengths = [len(x) for x in data["input_ids"]] if "input_ids" in data.column_names else None
        if lengths is None:
            return None
        longest = sorted(range(len(lengths)), key=lambda i: -lengths[i])
        model = trainer.model
        if getattr(trainer.args, "gradient_checkpointing", False) and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=getattr(
                trainer.args, "gradient_checkpointing_kwargs", None) or {"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        model.train()

        def step(b: int) -> float:
            rows = [data[i] for i in longest[:b]]
            batch = trainer.data_collator(rows)
            batch = {k: v.to(model.device) for k, v in batch.items() if hasattr(v, "to")}
            out = model(**batch)
            out.loss.backward()
            model.zero_grad(set_to_none=True)
            mask = batch.get("attention_mask")
            return float(mask.sum()) if mask is not None else float(batch["input_ids"].numel())

        choice, trials = pick_device_batch(step, cands, log)
        if choice is None:
            return None
    r = resolve_batch(effective, choice)
    args = trainer.args
    args.per_device_train_batch_size = r["device_batch"]
    args.gradient_accumulation_steps = r["accumulation"]
    trainer._train_batch_size = args.train_batch_size
    return {**r, "asked": "auto", "trials": trials}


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
    elif kind == "step" and isinstance(ev.get("step"), (int, float)):
        point = [float(ev.get("seconds") or 0.0), int(ev["step"]),
                 int(ev["tokens"]) if isinstance(ev.get("tokens"), (int, float)) else None]
        clock = dict(rt.get("clock") or {})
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
           "gradient_checkpointing": getattr(args, "gradient_checkpointing", None),
           "packing": getattr(args, "packing", None), **more}
    return {k: v for k, v in out.items() if v is not None}
