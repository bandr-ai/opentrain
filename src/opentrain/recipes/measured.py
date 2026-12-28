"""What earlier runs on this machine measured, so the next run of the same model starts from it.

A rule of thumb (``modal_backend.breakdown``: ~8,000 tokens/s over the size in billions) is one number for every
model, and it is wrong by different amounts for each: the kernels, the vocabulary, the attention and the sequence
lengths differ. So every training run that measured its pace leaves one record here, per model, method, GPU and
band of sequence length: real tokens per second, the micro-batch it ran with, and its peak memory. A quote reads
it before the rule of thumb (``best``), saying which kind of match it used; a launch passes the micro-batch that
was measured to fit to the worker (``hints``) only for a run of the same shape (``shape``: LoRA rank, maximum
length, trainer and every memory-relevant setting), and the worker still checks it on its own longest examples
before using it (``runtime.probe_trainer``).

Kept in ``<OpenTrain home>/measured.json``, newest first: a rolling history of at most ``PER_CONFIG`` runs per
model, method, GPU and band, and ``KEEP`` in all. Writes are locked, so jobs that finish together both land.
Nothing in it names a task or a dataset: only the model, the hardware and the shape of the work.
"""

from __future__ import annotations

import json
import math
import os
import statistics
import tempfile
import time
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

KEEP = 500
"""Records kept in all; the oldest go first."""

PER_CONFIG = 5
"""Runs kept per model, method, GPU and band: repeats of one configuration never push out the others."""

SAME_RUNS = 5
"""The newest comparable runs a quote takes the median of, so one slow (or fast) run does not set the price."""

IGNORED = ("device_batch", "runtime_hint", "resume_from", "thinking", "save_every_s", "keep_saves", "seed",
           "framework_default", "learning_rate_default", "rollouts_from")
"""Spec settings that do not change what a micro-batch costs in memory; every other one is part of the shape."""

FRESH_DAYS = 30
"""Older records are not used: images and libraries move, and with them the speed."""


def path() -> Path:
    from opentrain.kernel.home import home

    return home() / "measured.json"


def band(tokens_per_row: float | None) -> int | None:
    """The power of two at or above a run's mean tokens per example: runs this close in length share a pace."""
    if not tokens_per_row or tokens_per_row <= 0:
        return None
    return 2 ** max(6, math.ceil(math.log2(tokens_per_row)))


def load() -> list[dict[str, Any]]:
    try:
        data = json.loads(path().read_text())
    except (OSError, ValueError):
        return []
    return data if isinstance(data, list) else []


def shape(spec: Any) -> dict[str, Any]:
    """What a run's memory per row depends on besides the model and GPU, from its spec: the method, the LoRA rank,
    the maximum length, the training loop and every extra setting not known to be irrelevant (``IGNORED``), so an
    unknown one counts as different. A record's micro-batch is reused only by a run of the same shape."""
    extra = {k: v for k, v in sorted((getattr(spec, "extra", None) or {}).items()) if k not in IGNORED}
    return json.loads(json.dumps({"method": getattr(spec, "method", None), "lora_rank": getattr(spec, "lora_rank", None),
                                  "max_tokens": getattr(spec, "max_tokens", None),
                                  "framework": getattr(spec, "framework", None) or "", "extra": extra}, default=str))


@contextmanager
def _locked():
    """The whole read, change and replace of the file, one writer at a time (a lock file beside it)."""
    p = path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p.with_suffix(".lock"), "a+") as f:
        try:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX)
        except ImportError:  # no flock on this platform: one writer is the common case
            pass
        yield p


def _key(r: dict[str, Any]) -> tuple:
    return r.get("base_model"), r.get("method"), r.get("gpu"), r.get("band")


def _keep(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out, n = [], {}
    for r in rows:
        k = _key(r)
        n[k] = n.get(k, 0) + 1
        if n[k] <= PER_CONFIG:
            out.append(r)
    return out[:KEEP]


def _ran_out_of_memory(job: dict[str, Any]) -> bool:
    text = f"{job.get('error') or ''} {job.get('result') or ''}".lower()
    return "out of memory" in text or "outofmemory" in text


def record(job: dict[str, Any]) -> dict[str, Any] | None:
    """Keep what a finished (or stopped) training job measured, if it measured enough to trust: at least ten
    steps with real tokens. A job that failed keeps its pace but not its micro-batch (it is no evidence of a
    fit), and one that ran out of memory keeps nothing. Returns the record, or None when there was nothing to
    keep."""
    from opentrain.kernel.failures import FORECAST_AFTER_STEPS
    from opentrain.recipes.hardware import gpu_key

    seen, rt = dict(job.get("observed") or {}), job.get("runtime") or {}
    for k in ("tokens_per_s", "seconds_per_step"):  # what the run cost overall, not its last few steps
        if seen.get(f"{k}_run"):
            seen[k] = seen[f"{k}_run"]
    settings = rt.get("settings") or {}
    if not (job.get("base_model") and seen.get("tokens_per_s") and seen.get("seconds_per_step")
            and seen.get("steps_measured", 0) >= FORECAST_AFTER_STEPS) or _ran_out_of_memory(job):
        return None
    effective = settings.get("effective")
    per_row = seen["tokens_per_s"] * seen["seconds_per_step"] / effective if effective else None
    fit = job.get("state") != "failed"
    rec = {"base_model": job["base_model"], "method": job.get("method") or "sft",
           "gpu": gpu_key(rt.get("device") or rt.get("gpu")), "device": rt.get("device"), "band": band(per_row),
           "tokens_per_s": seen["tokens_per_s"], "seconds_per_step": seen["seconds_per_step"],
           "device_batch": settings.get("device_batch") if fit else None, "effective": effective,
           "longest_tokens": settings.get("longest_tokens"), "max_length": settings.get("max_length"),
           "gradient_checkpointing": settings.get("gradient_checkpointing"), "packing": settings.get("packing"),
           "shape": job.get("shape"), "peak_memory_gb": seen.get("peak_memory_gb"),
           "memory_gb": seen.get("memory_gb") or rt.get("memory_gb"), "utilization": seen.get("utilization"),
           "versions": rt.get("versions"), "job": job.get("id"), "at": time.time()}
    if not rec["gpu"]:
        return None
    with _locked() as p:
        rows = _keep([rec] + [r for r in load() if r.get("job") != rec["job"] or not rec["job"]])
        fd, tmp = tempfile.mkstemp(dir=p.parent, prefix="measured.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(rows, f, indent=1, default=str)
            os.replace(tmp, p)
        except BaseException:
            with suppress(OSError):
                os.unlink(tmp)
            raise
    return rec


def _fresh(r: dict[str, Any], now: float) -> bool:
    return now - float(r.get("at") or 0) < FRESH_DAYS * 86400


def _age(r: dict[str, Any], now: float) -> str:
    days = (now - float(r.get("at") or now)) / 86400
    return "today" if days < 1 else f"{days:.0f} day{'s' if days >= 1.5 else ''} ago"


def best(base_model: str, method: str, tokens_per_row: float | None = None,
         gpus: list[str] | None = None) -> dict[str, Any] | None:
    """What earlier runs of this model and method measured, for a quote: the median tokens/s of the newest
    ``SAME_RUNS`` comparable fresh runs, preferring the same band of sequence length and the first of ``gpus``
    that has one. ``match`` says what it is (``exact``; ``other GPU``, scaled by the quote; ``other length``,
    when no run of this length band was measured), and ``evidence`` says it in words with the band, GPU, run
    count and age. None when this model was never measured here."""
    now = time.time()
    rows = [r for r in load() if r.get("base_model") == base_model and r.get("method") == method and _fresh(r, now)]
    if not rows:
        return None
    want = band(tokens_per_row)
    same_band = [r for r in rows if want is not None and r.get("band") == want]
    pool = same_band or rows
    on = next(([r for r in pool if r.get("gpu") == g] for g in gpus or [] if any(r.get("gpu") == g for r in pool)),
              None)
    other_gpu = on is None and bool(gpus)
    pick = on or [r for r in pool if r.get("gpu") == pool[0].get("gpu")]
    runs = pick[:SAME_RUNS]
    match = ("other length" if want is not None and not same_band else "other GPU" if other_gpu else
             "exact" if want is not None else "length unknown")
    out = {**runs[0], "tokens_per_s": round(statistics.median(r["tokens_per_s"] for r in runs)), "runs": len(runs),
           "match": match}
    what = {"exact": "this length band on this GPU", "other GPU": f"on {out['gpu']}, scaled to this GPU",
            "other length": f"rows of about {out.get('band')} tokens, not this run's {want}",
            "length unknown": "a length band this run's could not be compared with"}[match]
    out["evidence"] = (f"median of {len(runs)} earlier run{'s' if len(runs) > 1 else ''} of this model "
                       f"({what}; newest {_age(runs[0], now)})")
    return out


def hints(base_model: str, method: str, effective: int, tokens_per_row: float | None = None,
          run_shape: dict[str, Any] | None = None) -> dict[str, int]:
    """``{device name: micro-batch}`` measured to fit on earlier runs of this model for a run of the same shape
    (``shape``), the same length band, and whose micro-batch divides this run's effective batch. Anything unknown
    on either side (no shape, no length) gives no hint: the worker probes instead. A hint is a starting point the
    worker checks on its own longest examples (``runtime.probe_trainer``), never used unchecked."""
    if run_shape is None or tokens_per_row is None:
        return {}
    now = time.time()
    want = band(tokens_per_row)
    out: dict[str, int] = {}
    for r in load():
        if (r.get("base_model") == base_model and r.get("method") == method and _fresh(r, now)
                and r.get("device") and r.get("device_batch") and effective % int(r["device_batch"]) == 0
                and r.get("band") == want and r.get("shape") == run_shape):
            out.setdefault(str(r["device"]), int(r["device_batch"]))
    return out
