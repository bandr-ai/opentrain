"""Frameworks whose own training loop runs on a Modal GPU: TRL, ART, SkyRL.

Each is described once by an ``External``: the pinned image it needs, the GPUs, which methods and recipe
options its runner applies, and the runner script (``frameworks/runners/<name>_run.py``) that drives the
framework's real Python API. Modal runs every one the same way (``OT_MODAL_MODE=framework`` in
``backends/opentrain_modal.py``): the runner gets the job's spec and rows, prints OpenTrain events on
stdout (``OT_EVENT {...}``) and leaves a PEFT LoRA adapter at ``/vol/adapters/<job>``. So cost, cancel,
stop-early, following a dropped stream, serving the adapter and scoring it are the ones every Modal job
already has; only the loop differs.

The runners import the shared reward (``gpu_train.grader_fn`` + ``algorithm.shaped``) shipped next to
them, so a reward means the same thing under every framework.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from opentrain.kernel.plugs import Capabilities, TrainSpec

RUNNERS = Path(__file__).with_name("runners")
BACKENDS = Path(__file__).parents[1] / "backends"
CUDA = "nvidia/cuda:12.9.0-devel-ubuntu22.04"
EVENT = "OT_EVENT "
"""A runner's event line on stdout; every other line is the framework's own output."""

_TROUBLE = re.compile(r"Traceback|Error|error:|CUDA out of memory|Killed", re.I)


def shipped(runner: str) -> dict[str, Path]:
    """Files copied next to the runner on the GPU (``/root/<name>``): the runner, its helpers, the shared
    recipes and the graders."""
    return {runner: RUNNERS / runner, "common.py": RUNNERS / "common.py",
            "gpu_train.py": BACKENDS / "gpu_train.py", "algorithm.py": BACKENDS / "algorithm.py",
            "diagnostics.py": BACKENDS.parent / "data" / "diagnostics.py",  # TRL splits by trace before windowing
            "defaults.py": BACKENDS.parent / "defaults.py",  # algorithm reads its settings from it
            "checkpoints.py": BACKENDS / "checkpoints.py",  # gpu_train imports it and windows at the top
            "runtime.py": BACKENDS / "runtime.py",  # measured settings, memory and the libraries' notices
            "fastpath.py": BACKENDS / "fastpath.py",  # the kernel packages built for this torch
            "windows.py": BACKENDS.parent / "data" / "windows.py",
            "graders.py": BACKENDS.parents[1] / "evals" / "graders.py", "skyrl_env.py": RUNNERS / "skyrl_env.py",
            "trl_run.py": RUNNERS / "trl_run.py",
            "adapter_names.py": BACKENDS / "adapter_names.py",  # the adapter's layers against the served checkpoint
            "opentrain_reward.py": RUNNERS / "opentrain_reward.py"}  # a researched framework's RL reward  # its GRPO and GKD settings, for runners that load models their own way


@dataclass(frozen=True)
class External:
    name: str
    runner: str
    pins: tuple[str, ...]
    """pip requirements, every version pinned: the image is rebuilt only when these change."""
    methods: tuple[str, ...]
    options: dict[str, tuple[str, ...]]
    docs: str
    """What the runner was written against (package versions and the source read)."""
    base: str = CUDA
    python: str | None = "3.12"
    """Python for the image; None for a base image that brings its own."""
    env: dict[str, str] = field(default_factory=dict)
    gpus_per_job: int = 1
    traces: bool = False
    """Its SFT keeps agent traces whole (tool calls, tool results, every assistant turn)."""
    resumes: bool = False
    """Its runner saves on OpenTrain's cadence and before the time limit, and goes on from ``extra.resume_from``
    (``common.durable``). A framework without it refuses ``resume_from`` instead of starting over silently."""
    starts: bool = False
    """Its runner goes on from an earlier run's adapter (``extra.init_from``, ``common.start_dir``). A framework
    without it refuses ``init_from`` instead of training from the base model unsaid."""
    note: str = ""

    def capabilities(self, trainer: str) -> Capabilities | None:
        if trainer != "modal":
            return None
        return Capabilities(self.name, "modal", self.methods, self.options, traces=self.traces, note=self.note)

    def gpus(self, spec: TrainSpec, jobs: list[dict[str, Any]] | None = None) -> list[str]:
        """GPUs to ask Modal for, in order: the ones that hold one run of this framework (``hardware.train_memory``
        with its own memory, or what a run of it measured in this project: ``jobs``), or ``extra["gpus"]`` of them
        for a framework that spreads over several (``H100:2``)."""
        from opentrain.recipes.backends.modal_backend import _seq_tokens, loop_gpu
        from opentrain.recipes.hardware import measured_need

        extra = spec.extra or {}
        n = int(extra.get("gpus") or self.gpus_per_job)
        if extra.get("gpu"):  # the person's choice: text (``H100 or H200``) or the list ``_with_train_gpu`` stores
            g = extra["gpu"]
            if isinstance(g, str):
                from opentrain.kernel.trainfile import gpu_list

                one = gpu_list(g)
            else:
                one = [str(x) for x in g]
        elif n > 1:
            from opentrain.recipes import hardware

            one = hardware.by_peak(["H100", "H200", "B200"])
        else:
            one = loop_gpu(spec.base_model, spec.method, extra.get("teacher"), spec.max_tokens, _seq_tokens(spec),
                           framework=self.name,
                           measured=measured_need(jobs, spec.base_model, spec.method, self.name, spec.max_tokens))
        return [g if ":" in g or n == 1 else f"{g}:{n}" for g in one]

    def image(self) -> dict[str, Any]:
        """What ``opentrain_modal`` builds the container from (JSON: it crosses into Modal by environment)."""
        return {"name": self.name, "base": self.base, "python": self.python, "pip": list(self.pins),
                "env": {"HF_XET_HIGH_PERFORMANCE": "1", "PYTHONPATH": "/root", **self.env},
                "runner": self.runner, "files": {k: str(v) for k, v in shipped(self.runner).items()}}

    def build(self, spec: TrainSpec) -> dict[str, Any]:
        """Everything a run would use, nothing started: what a dry run prints."""
        from opentrain.recipes.backends.algorithm import settings

        s = settings({"method": spec.method, "extra": spec.extra})
        return {"framework": self.name, "trainer": "modal", "method": spec.method, "base_model": spec.base_model,
                "gpu": self.gpus(spec), "image": {"base": self.base, "python": self.python, "pip": list(self.pins)},
                "runner": f"frameworks/runners/{self.runner}",
                "command": f"python /root/{self.runner} spec.json rows.jsonl /vol/adapters/<job>",
                "settings": {k: v for k, v in s.items() if k not in ("grader", "framework")},
                "lora_rank": spec.lora_rank, "learning_rate": spec.learning_rate, "docs": self.docs}

    def parse(self, line: str) -> dict[str, Any] | None:
        """One line of the framework's own output as an OpenTrain event: errors are logged, the rest of its
        chatter is not (the runner reports steps itself)."""
        at = line.find(EVENT)  # Ray prefixes a worker's lines with "(entry pid=...)"
        if at >= 0:
            import json

            try:
                return json.loads(line[at + len(EVENT):])
            except ValueError:
                return None
        if _TROUBLE.search(line):
            return {"event": "log", "note": f"{self.name}: {line.strip()[:400]}"}
        return None
