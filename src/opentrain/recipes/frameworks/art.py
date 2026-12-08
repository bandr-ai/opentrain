"""ART (OpenPipe's Agent Reinforcement Trainer) on a Modal GPU, through its ``LocalBackend``: ART serves the
model with vLLM, the runner rolls out through ``model.openai_client()``, scores each answer with the
dataset's grader and trains each group with ``backend.train`` (ART's own loss and advantages).

Written against openpipe-art 0.5.24, read from its source: ``art.TrainableModel(name, run_name, project,
base_model)``, ``await model.register(backend)``, ``art.Trajectory(messages_and_choices, reward)``,
``art.TrajectoryGroup``, ``LocalBackend.train(model, groups, learning_rate=...)``; the adapter is the step's
checkpoint folder (``art.utils.output_dirs.get_step_checkpoint_dir``)."""

from __future__ import annotations

from opentrain.recipes.frameworks.remote import External

FRAMEWORK = External(
    name="art", runner="art_run.py",
    pins=("openpipe-art[backend]==0.5.24",),
    methods=("rl",),
    options={"rl": ("length_penalty",)},
    docs="openpipe-art 0.5.24: TrainableModel, LocalBackend.train, Trajectory, TrajectoryGroup",
    note="ART picks the LoRA layers itself (lora_target is refused); LocalBackend trains with its default GRPO-style loss",
)
capabilities = FRAMEWORK.capabilities
