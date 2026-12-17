"""Saves during training, so a crash, a preemption or a time limit never loses what was trained.

A run saves its adapter (and what it needs to go on: the optimizer, the step) every ``every_steps``
steps or ``every_minutes`` minutes, whichever comes first, and keeps the newest ``keep`` saves. Near
the trainer's hard time limit it saves once more and stops, so a run that would have been killed ends
with its adapter. A run started with ``resume_from`` goes on from the newest save of that job.

Where saves live is the trainer's: the Modal volume next to the adapter, the pod's work folder,
OpenTrain's models folder for a local run (Tinker keeps its own, see ``tinker_worker``). Each trainer
names a folder ``.../checkpoints``; a save is ``step-<n>`` (``checkpoint-<n>`` from the HF trainer).

Standard library only: this file is shipped next to ``gpu_train.py`` to Modal and RunPod. Knobs, in a
spec's ``extra``: ``checkpoint_every_steps``, ``checkpoint_every_minutes``, ``checkpoint_keep``.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from collections.abc import Callable
from typing import Any

DEFAULTS = {"every_steps": 50, "every_minutes": 15.0, "keep": 2}
META = "opentrain-checkpoint.json"
_STEP = re.compile(r"^(?:step|checkpoint)-(\d+)$")


def plan(extra: dict[str, Any] | None) -> dict[str, Any]:
    """The cadence for a run: the defaults, overridden by the spec's ``extra``."""
    e = extra or {}
    return {"every_steps": max(1, int(e.get("checkpoint_every_steps") or DEFAULTS["every_steps"])),
            "every_minutes": max(1.0, float(e.get("checkpoint_every_minutes") or DEFAULTS["every_minutes"])),
            "keep": max(1, int(e.get("checkpoint_keep") or DEFAULTS["keep"]))}


class Cadence:
    """Whether a save is due at a step: ``every_steps`` steps or ``every_minutes`` since the last one."""

    def __init__(self, every_steps: int, every_minutes: float, *, now: Callable[[], float] = time.time,
                 last_step: int = 0):
        self.every_steps, self.every_s, self.now = every_steps, every_minutes * 60, now
        self.last_step, self.last_at = last_step, now()

    def due(self, step: int) -> bool:
        if step <= self.last_step:
            return False
        return step - self.last_step >= self.every_steps or self.now() - self.last_at >= self.every_s

    def mark(self, step: int) -> None:
        self.last_step, self.last_at = step, self.now()


def margin(cap_s: float) -> float:
    """How long before a hard limit to save and stop: 10 minutes or 5%, capped at a fifth of short runs."""
    return min(0.2 * cap_s, max(600.0, 0.05 * cap_s))


class Deadline:
    """The trainer's hard time limit, less a margin to save in. ``None`` cap: no limit (never reached)."""

    def __init__(self, cap_s: float | None, *, started: float | None = None, now: Callable[[], float] = time.time):
        self.now = now
        self.cap_s = cap_s
        self.at = None if not cap_s else (started if started is not None else now()) + cap_s - margin(cap_s)

    def reached(self) -> bool:
        return self.at is not None and self.now() >= self.at

    def left(self) -> float | None:
        return None if self.at is None else self.at - self.now()


def step_of(name: str) -> int | None:
    m = _STEP.match(name)
    return int(m.group(1)) if m else None


HF_DONE = "trainer_state.json"
"""What the HF trainer writes last in a ``checkpoint-<n>``: its save is whole once this is there."""


def complete(path: str) -> bool:
    """A save that finished writing: ours write ``META`` last, the HF trainer ``trainer_state.json``. A save
    cut off by a crash or the time limit has neither, and resuming from it would load half a state."""
    return os.path.isfile(os.path.join(path, META)) or os.path.isfile(os.path.join(path, HF_DONE))


def saves(root: str, *, whole: bool = False) -> list[tuple[int, str]]:
    """The saves under ``root``, oldest first, as (step, path); ``whole``: only the ones that finished writing."""
    if not root or not os.path.isdir(root):
        return []
    out = [(n, os.path.join(root, d)) for d in os.listdir(root) if (n := step_of(d)) is not None
           and os.path.isdir(os.path.join(root, d)) and (not whole or complete(os.path.join(root, d)))]
    return sorted(out)


def latest(root: str) -> tuple[int, str] | None:
    """The newest whole save under ``root`` (a folder of saves, or one save itself), or None."""
    if root and step_of(os.path.basename(os.path.normpath(root))) is not None and os.path.isdir(root):
        return (step_of(os.path.basename(os.path.normpath(root))), root) if complete(root) else None
    found = saves(root, whole=True)
    return found[-1] if found else None


def prune(root: str, keep: int) -> list[str]:
    """Remove all but the newest ``keep`` saves; return what was removed."""
    gone = [p for _, p in saves(root)[:-keep]] if keep > 0 else []
    for p in gone:
        shutil.rmtree(p, ignore_errors=True)
    return gone


def step_dir(root: str, step: int) -> str:
    return os.path.join(root, f"step-{step}")


def write_meta(path: str, step: int, **info: Any) -> None:
    with open(os.path.join(path, META), "w") as f:
        json.dump({"step": step, "saved_at": time.time(), **info}, f)


def read_meta(path: str) -> dict[str, Any]:
    try:
        with open(os.path.join(path, META)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_record(step: int, path: str, extra: dict[str, Any] | None = None, rounds: int = 0) -> dict[str, Any]:
    """What a job record holds after a save: where to resume from (and, for rejection sampling, the rounds
    finished), and when the last save landed against how often one is due, so a job whose saves stop landing
    is noticed while it still runs."""
    import time as _time

    return {"resume": {"step": step, "path": path, **({"rounds": rounds} if rounds else {})},
            "last_save_at": _time.time(),
            "save_every_s": plan(extra)["every_minutes"] * 60}


def saved_note(step: int, total: int | None = None) -> str:
    return f"saved step {step}{f'/{total}' if total else ''} · resumable"


def cap_note(step: int) -> str:
    return f"stopped at the time cap, adapter saved at step {step}"


def kept_note(step: int, job_id: str) -> str:
    return f"the save at step {step} is kept: start again with resume_from={job_id} to go on from it"


def trainer_callback(cadence: Cadence, deadline: Deadline, *, on_saved: Callable[[int], None],
                     on_cap: Callable[[int], None], base: Any = None):
    """A callback for the HF trainer: ask it to save when a save is due, and to save and stop at the
    deadline. ``base`` is ``transformers.TrainerCallback`` (given in tests)."""
    if base is None:
        from transformers import TrainerCallback as base  # noqa: N813 - imported where the trainer runs

    class Saves(base):
        capped = False

        def on_step_end(self, args, state, control, **kw):
            step = state.global_step
            if not self.capped and deadline.reached():
                self.capped = True
                control.should_save = True
                control.should_training_stop = True
                on_cap(step)
            elif cadence.due(step):
                control.should_save = True
            return control

        def on_save(self, args, state, control, **kw):
            cadence.mark(state.global_step)
            on_saved(state.global_step)
            return control

    return Saves()
