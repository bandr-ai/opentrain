"""Unsloth on a Modal GPU: every method OpenTrain trains on a GPU with TRL (SFT, GRPO, on-policy distillation),
on a model Unsloth's loader made: its own fast paths for the architectures it has them for, its generic
patched path for any other transformers model, 16-bit LoRA or 4-bit QLoRA, and for RL its vLLM engine on the
same weights the trainer updates (``fast_inference``: one copy of the model instead of two).

Pinned to commits of Unsloth's main branch, not a release: the newest release (unsloth 2026.12.9) caps
transformers at 5.18.0 and, with TRL 1.19, cannot sit next to vLLM 0.34, so it could not run RL. These commits
resolve with exactly the versions OpenTrain's own images use (torch 2.14.0, transformers 5.22.2, trl 1.19.0,
vllm 0.34.0, datasets 5.2.0), so the kernel wheels ``fastpath`` keeps fit here too. The weekly version check
reports Unsloth's releases; once one has these pins, pin it instead.

The default framework on Modal (``frameworks.DEFAULT``) for every job it runs as asked; the runner configures it as
Unsloth's docs do (``runners/unsloth_run``), and a job that fails before its first step reruns on OpenTrain's own
loop (``modal_backend.run``).

OpenTrain's settings, not Unsloth's defaults: 16-bit LoRA unless extra.load_in_4bit; no packing (Unsloth turns
it on by default, and it changes what each step sees); the AdamW every other path uses (its patched configs
switch to 8-bit AdamW; extra.optim picks another); its statistics call off. RL and OPD take TRL's runner's
settings (``trl_run.grpo_parts``, ``gkd_parts``), so a recipe means the same thing under both.
extra.fast_inference false: TRL's own colocated vLLM instead of Unsloth's engine.

Unsloth is AGPL-3.0 (much of it) and unsloth_zoo LGPL-3.0; both are installed from their repositories at image
build, opt-in, and not changed here.
"""

from __future__ import annotations

from opentrain.recipes.backends.runtime import TUNING
from opentrain.recipes.frameworks.remote import External
from opentrain.recipes.models import SERVE_VLLM

UNSLOTH_COMMIT = "9daf0862f233a8e58af595be735a926bc8ff649e"  # main, 2026-12-17
ZOO_COMMIT = "8b8af5c5470bb5bfc3d6219d74ed4971171ae4cd"  # main, 2026-12-17
RELEASED = "2026.12.9"
"""The newest release when the commits were pinned: what the weekly version check compares against."""

FRAMEWORK = External(
    name="unsloth", runner="unsloth_run.py",
    # resolved together for Linux and Python 3.12 (uv pip compile); bitsandbytes for 4-bit QLoRA
    # each commit's tarball from GitHub: exact, and no git needed in the image
    pins=(f"unsloth @ https://github.com/unslothai/unsloth/archive/{UNSLOTH_COMMIT}.tar.gz",
          f"unsloth_zoo @ https://github.com/unslothai/unsloth-zoo/archive/{ZOO_COMMIT}.tar.gz",
          "torch==2.14.0", "torchvision==0.29.0", "transformers==5.22.2", "trl[vllm,peft]==1.19.0",
          f"vllm=={SERVE_VLLM}", "peft==0.22.0", "datasets==5.2.0", "accelerate==1.16.0", "bitsandbytes==0.51.0",
          "pillow==13.0.0"),
    methods=("sft", "rl", "opd"),
    # thinking: the host stamps it on every row (``modal_backend.template_rows``) and the runner renders with it
    # TUNING: LoRA alpha and dropout, warmup, schedule, weight decay, clipping, optimizer (``runtime.tuning``)
    options={"sft": ("thinking", "lora_target", *TUNING), "rl": ("thinking", "length_penalty", "lora_target", *TUNING),
             "opd": ("thinking", "lora_target", *TUNING)},
    docs="unsloth main @ 9daf086: FastLanguageModel.from_pretrained(fast_inference=...) / get_peft_model, then "
         "trl 1.19.0 SFTTrainer, GRPOTrainer, trl.experimental.gkd.GKDTrainer",
    # no statistics call to the Hub on load; its compile cache in the container; vLLM in this process
    env={"UNSLOTH_DISABLE_STATISTICS": "1", "UNSLOTH_COMPILE_LOCATION": "/tmp/unsloth_compiled_cache",
         "VLLM_ENABLE_V1_MULTIPROCESSING": "0"},
    traces=True,
    resumes=True,
    starts=True,
    note="the default on Modal when a job names no framework; configured as Unsloth's docs say (LoRA on every linear layer unless the recipe names "
         "others, as on every loop; Unsloth checkpointing, loss on the answers only); 16-bit LoRA unless "
         "extra.load_in_4bit; RL samples on Unsloth's vLLM engine (one copy of the weights) or, where that fails to "
         "load, TRL's; OPD's teacher must share the student's tokenizer; a one-off compile before the first step",
)
capabilities = FRAMEWORK.capabilities
