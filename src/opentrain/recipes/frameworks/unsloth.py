"""Unsloth on a Modal GPU: SFT with LoRA through Unsloth's loader (its own fast paths for the architectures it
has them for, its generic patched path for any other transformers model) and TRL's ``SFTTrainer``, which
Unsloth patches when it is imported first.

Written against unsloth 2026.12.9 and unsloth_zoo 2026.12.7 (``FastLanguageModel.from_pretrained``:
``load_in_4bit`` defaults to True, ``load_in_16bit``, ``full_finetuning``; ``get_peft_model`` takes "all-linear";
``use_gradient_checkpointing="unsloth"`` keeps activations in CPU memory). That release caps transformers at
5.18.0 (its PyPI metadata), so the image has its own versions instead of OpenTrain's training image's; with no
vLLM in it (Unsloth's datasets cap and vLLM 0.34's huggingface-hub floor conflict), only SFT runs here.

Settings OpenTrain decides, not Unsloth's defaults: 16-bit LoRA (4-bit only with extra.load_in_4bit), no
packing (Unsloth turns it on by default, and it changes what each step sees), the AdamW every other path uses
(its patched config switches to 8-bit AdamW; extra.optim picks another), its statistics call off. Its
kernels for linear-attention layers come with it; the compiled packages a model's fast paths use besides
(causal-conv1d, mamba-ssm) are the ones ``fastpath`` built for this torch, installed before the model loads.

License: PyPI lists Apache-2.0, but most of the unsloth package's files carry AGPL-3.0 headers and ``import
unsloth`` loads some of them; unsloth_zoo is LGPL-3.0. It is pip-installed into the image at build, never
copied into OpenTrain.
"""

from __future__ import annotations

from opentrain.recipes.frameworks.remote import External

FRAMEWORK = External(
    name="unsloth", runner="unsloth_run.py",
    # resolved together for Linux and Python 3.12 (uv pip compile): torch 2.14.0 (CUDA 13.0, the same torch as
    # OpenTrain's own images, so the kernel wheels ``fastpath`` keeps fit), triton 3.8.0, huggingface-hub 1.33
    pins=("unsloth==2026.12.9", "unsloth_zoo==2026.12.7", "torch==2.14.0", "torchvision==0.29.0",
          "transformers==5.18.0", "trl==1.19.0", "peft==0.22.0", "datasets==4.8.5", "accelerate==1.16.0",
          "bitsandbytes==0.51.0", "xformers==0.0.36", "pillow==13.0.0"),
    methods=("sft",),
    options={"sft": ("lora_target",)},
    docs="unsloth 2026.12.9: FastLanguageModel.from_pretrained / get_peft_model, then trl 1.19.0 SFTTrainer",
    # no statistics call to the Hub on load; its compile cache in the container, not the working directory
    env={"UNSLOTH_DISABLE_STATISTICS": "1", "UNSLOTH_COMPILE_LOCATION": "/tmp/unsloth_compiled_cache"},
    traces=True,
    note="SFT only (no vLLM in its image); 16-bit LoRA unless extra.load_in_4bit; packing off",
)
capabilities = FRAMEWORK.capabilities
