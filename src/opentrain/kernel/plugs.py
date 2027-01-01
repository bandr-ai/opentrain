"""What each plug must do (plan: "What each plug must do").

Every axis is pluggable: the trainer backend, the base model, the serving, and the agent that
attempts tasks. The core talks only to these protocols; a new backend is one module that
implements one of them and registers itself in ``BACKENDS`` / ``RUNNERS``.

Data shapes are plain dataclasses so they serialise straight into the run record.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from opentrain.recipes.defaults import DEFAULTS

JobState = Literal["queued", "running", "succeeded", "failed", "cancelled"]


# ---------------------------------------------------------------- training


@dataclass(frozen=True)
class TrainSpec:
    """One training job. ``data`` is a JSONL file of chat examples (see ``opentrain.recipes.data.sft``)."""

    base_model: str
    data: Path
    method: Literal["sft", "rejection", "opd", "rl"] = "sft"
    """sft, rejection sampling, on-policy distillation or RL (GRPO); see ``opentrain.recipes.backends.gpu_train``."""
    lora_rank: int = DEFAULTS["sft"]["lora_rank"]
    epochs: int = DEFAULTS["sft"]["epochs"]
    learning_rate: float = DEFAULTS["sft"]["learning_rate"]
    batch_size: int = DEFAULTS["sft"]["batch_size"]
    """Unset settings: ``recipes.defaults.DEFAULTS``, the one table (launches fill a method's own from it)."""
    max_tokens: int = 16384
    name: str = "opentrain"
    extra: dict[str, Any] = field(default_factory=dict)
    framework: str = ""
    """The training loop that runs the job (``opentrain.recipes.frameworks``). Empty: the trainer's own (our loop on
    modal, runpod and local; Tinker's on tinker; Fireworks' on fireworks)."""


def trainer_defaults(trainer: str, method: str | None) -> dict[str, Any]:
    """Settings a trainer runs better with than ``TrainSpec``'s defaults, used when the call leaves them out.

    Tinker SFT: a step costs about the same wall time whatever its size (the round trip dominates), so 16
    examples a step halves the run against 8 with the same passes over the data."""
    if trainer == "tinker" and (method or "sft") == "sft":
        return {"batch_size": 16}
    return {}


RECIPE_OPTIONS = ("thinking", "prefer", "length_penalty", "lora_target", "validation_fraction")
"""Recipe settings (``TrainSpec.extra`` keys) that change what is learned. A loop that does not apply one
refuses it up front instead of dropping it, so a run never claims a recipe it did not run."""


@dataclass(frozen=True)
class Capabilities:
    """What one framework's loop runs on one trainer: the methods, and per method the recipe options it
    applies. Every check, refusal and menu reads these, so what OpenTrain offers is what each loop does."""

    framework: str
    trainer: str
    methods: tuple[str, ...]
    options: dict[str, tuple[str, ...]] = field(default_factory=dict)
    """Per method, the ``RECIPE_OPTIONS`` its loop applies. Any other one set is refused."""
    traces: bool = False
    """SFT on multi-turn agent traces (tool calls, many turns), not only prompt-answer pairs."""
    attempts: tuple[str, ...] = ()
    """Methods that learn from a batch of scored attempts at coding tasks (``extra["environment"] = "attempts"``,
    ``rl_update``): pi's transcripts over many turns with tools, each task's tests the reward."""
    note: str = ""

    def public(self) -> dict[str, Any]:
        return {"framework": self.framework, "trainer": self.trainer, "methods": list(self.methods),
                "options": {m: list(self.options.get(m, ())) for m in self.methods}, "agent_traces": self.traces,
                **({"from_attempts": list(self.attempts)} if self.attempts else {}),
                **({"note": self.note} if self.note else {})}


@dataclass(frozen=True)
class JobStatus:
    job_id: str
    state: JobState
    cost_usd: float = 0.0
    """Cost accrued so far. Backends that cannot report it return an estimate and say so in ``detail``."""
    checkpoint: str | None = None
    """Set once ``state == 'succeeded'``: what ``Registry.add(checkpoint=...)`` stores."""
    progress: float | None = None
    detail: str = ""
    logs: list[str] = field(default_factory=list)
    loss: float | None = None
    """The latest training loss, when the backend reports one (drawn as a curve by clients)."""
    reward: float | None = None
    """RL-style methods: the mean reward (grader score) of the latest step's samples."""
    metrics: dict[str, float] = field(default_factory=dict)
    """Other numbers the method reports as it trains (val_loss, kl, signal, length, solved, kept), latest value."""
    runtime: dict[str, Any] = field(default_factory=dict)
    """What the run measured about itself (``recipes.backends.runtime.fold``): device, settings it runs with, step
    clock in worker seconds and real tokens, peak memory, the libraries' notices. Fields it cannot know are absent."""

    @property
    def done(self) -> bool:
        return self.state in ("succeeded", "failed", "cancelled")


@runtime_checkable
class TrainerBackend(Protocol):
    """Launch a job, stream logs, cancel, report cost as it accrues."""

    name: str

    def available(self) -> tuple[bool, str]:
        """Whether this backend can run here (keys, packages, hardware), and if not, what is missing."""
        ...

    def estimate(self, spec: TrainSpec) -> float:
        """Dollars this job is expected to cost. Counted in the spend from launch until it settles."""
        ...

    def launch(self, spec: TrainSpec) -> str:
        ...

    def status(self, job_id: str) -> JobStatus:
        ...

    def cancel(self, job_id: str) -> None:
        ...


# ---------------------------------------------------------------- serving


@dataclass(frozen=True)
class Endpoint:
    """An OpenAI-compatible chat endpoint for a model version."""

    base_url: str
    model: str
    api_key_env: str | None = None
    """Name of the environment variable holding the key; never the key itself."""
    extra: dict[str, Any] | None = None
    """Fields added to every chat request, e.g. ``chat_template_kwargs`` to turn a model's thinking off on
    vLLM. Base and trained versions of one model get the same ones, so before and after are comparable."""
    usd_per_mtok_in: float = 0.0
    """What the provider bills per million tokens, prompt and answer; 0 where the bill is GPU time."""
    usd_per_mtok_out: float = 0.0


# ---------------------------------------------------------------- attempting tasks


@dataclass
class Step:
    """One model turn in an attempt: what the model said or called, and how long it took."""

    role: Literal["assistant", "tool"]
    content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_call_id: str | None = None
    seconds: float = 0.0


UNGRADED_ENDS = ("model_error", "crashed", "environment")
"""How an attempt can end without saying anything about the model: the endpoint refused or dropped it, the
runner crashed, or the task's box never came up. Such an attempt is ungraded: it is left out of pass rates,
training data and rewards, and reported on its own. Never a 0."""


@dataclass
class Attempt:
    task_id: str
    model: str
    passed: bool | None
    """None until verified."""
    seconds: float
    """End-to-end wall clock, retries and tool time included."""
    model_seconds: float | None = 0.0
    """Time spent waiting on the model; None when the runtime does not measure it (pi in a container)."""
    tool_calls: int = 0
    tokens_in: int = 0
    tokens_out: int | None = 0
    """None when the runtime did not report it: unknown, not zero."""
    cost_usd: float = 0.0
    patch: str = ""
    """The diff the attempt left in the workspace."""
    messages: list[dict[str, Any]] = field(default_factory=list)
    """The full transcript in OpenAI chat format, for training on (never for held-out tasks)."""
    windows: list[list[dict[str, Any]]] = field(default_factory=list)
    """When the agent summarised its own context on the way: the conversations the model was really sent, in order
    (``harbor.context_windows``), which is what training on this attempt uses. Empty: ``messages`` is what it saw,
    unless the record cannot say (``harbor.attempt_context``)."""
    error: str | None = None
    end_reason: str = ""
    """How the attempt ended: finished (called finish), stopped (answered without a tool call),
    out_of_tokens (the turn hit the token cap before acting, again and again), max_steps, timed_out,
    model_error, crashed. Shown in the job log and to the agent, so a failure says what kind it is."""
    settings: dict[str, Any] = field(default_factory=dict)
    """The inference settings the attempt ran with (max tokens per turn, temperature, request extras)."""
    session_id: str = ""
    """The chat whose job made this attempt, so that chat's tabs show it (empty for older attempts)."""
    job_id: str = ""
    """The sampling job that made it: one batch from one model, what an RL update learns from (``rl_update``)."""

    @property
    def steps(self) -> int:
        return sum(1 for m in self.messages if m.get("role") == "assistant")

    @property
    def graded(self) -> bool:
        """False when the attempt ended for a reason that is not the model's (see ``UNGRADED_ENDS``)."""
        return self.end_reason not in UNGRADED_ENDS


@runtime_checkable
class AgentRunner(Protocol):
    """Runs one model on one task in a prepared workspace and returns what it did.

    The runner does not verify; the caller runs the task's verifier on the workspace afterwards,
    so no runner (and no model) can grade itself.
    """

    name: str

    def attempt(self, instruction: str, workspace: Path, *, task_id: str, timeout: float) -> Attempt:
        ...
