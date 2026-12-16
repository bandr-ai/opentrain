"""What earlier runs on this machine measured, so the next run of the same model starts from it.

A rule of thumb (``modal_backend.breakdown``: ~8,000 tokens/s over the size in billions) is one number for every
model, and it is wrong by different amounts for each: the kernels, the vocabulary, the attention and the sequence
lengths differ. So every training run that measured its pace leaves one record here, per model, method, GPU and
band of sequence length: real tokens per second, the micro-batch it ran with, and its peak memory. A quote reads
it before the rule of thumb (``best``), and a launch passes the micro-batch that was measured to fit to the
worker (``hints``), which then skips its probe.

Kept in ``<OpenTrain home>/measured.json``, newest first, at most ``KEEP`` records. Nothing in it names a task or
a dataset: only the model, the hardware and the shape of the work.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

KEEP = 500
"""Records kept; the oldest go first."""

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


def record(job: dict[str, Any]) -> dict[str, Any] | None:
    """Keep what a finished (or stopped) training job measured, if it measured enough to trust: at least ten
    steps with real tokens. Returns the record, or None when there was nothing to keep."""
    from opentrain.kernel.failures import FORECAST_AFTER_STEPS
    from opentrain.recipes.hardware import gpu_key

    seen, rt = job.get("observed") or {}, job.get("runtime") or {}
    settings = rt.get("settings") or {}
    if not (job.get("base_model") and seen.get("tokens_per_s") and seen.get("seconds_per_step")
            and seen.get("steps_measured", 0) >= FORECAST_AFTER_STEPS):
        return None
    effective = settings.get("effective")
    per_row = seen["tokens_per_s"] * seen["seconds_per_step"] / effective if effective else None
    rec = {"base_model": job["base_model"], "method": job.get("method") or "sft",
           "gpu": gpu_key(rt.get("device") or rt.get("gpu")), "device": rt.get("device"), "band": band(per_row),
           "tokens_per_s": seen["tokens_per_s"], "seconds_per_step": seen["seconds_per_step"],
           "device_batch": settings.get("device_batch"), "effective": effective,
           "peak_memory_gb": seen.get("peak_memory_gb"), "memory_gb": seen.get("memory_gb"),
           "utilization": seen.get("utilization"), "versions": rt.get("versions"), "job": job.get("id"),
           "at": time.time()}
    if not rec["gpu"]:
        return None
    p = path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(([rec] + load())[:KEEP], indent=1, default=str))
    tmp.replace(p)
    return rec


def _fresh(r: dict[str, Any], now: float) -> bool:
    return now - float(r.get("at") or 0) < FRESH_DAYS * 86400


def best(base_model: str, method: str, tokens_per_row: float | None = None,
         gpus: list[str] | None = None) -> dict[str, Any] | None:
    """The newest fresh record of this model and method, on the first of ``gpus`` that has one (else any GPU),
    preferring the same band of sequence length. None when this model was never measured here."""
    now = time.time()
    rows = [r for r in load() if r.get("base_model") == base_model and r.get("method") == method and _fresh(r, now)]
    if not rows:
        return None
    want = band(tokens_per_row)
    same = [r for r in rows if want is None or r.get("band") == want] or rows
    for g in gpus or []:
        on = [r for r in same if r.get("gpu") == g]
        if on:
            return on[0]
    return same[0]


def hints(base_model: str, method: str, effective: int, tokens_per_row: float | None = None) -> dict[str, int]:
    """``{device name: micro-batch}`` measured to fit on earlier runs of this model and method in the same band,
    for a run of the same effective batch: what the worker uses instead of probing again."""
    now = time.time()
    want = band(tokens_per_row)
    out: dict[str, int] = {}
    for r in load():
        if (r.get("base_model") == base_model and r.get("method") == method and _fresh(r, now)
                and r.get("device") and r.get("device_batch") and effective % int(r["device_batch"]) == 0
                and (want is None or r.get("band") == want)):
            out.setdefault(str(r["device"]), int(r["device_batch"]))
    return out
