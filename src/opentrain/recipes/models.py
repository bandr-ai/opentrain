"""The models OpenTrain knows how to train and serve, and what each needs.

Picking a student model should pick a working setup: which trainers can tune it, the vLLM flags
that make its tool calls come back as tool calls (a coding agent is useless without them), how long
a context to serve, and roughly what it costs. Facts here come from each model's card and vLLM
recipe (read 2026-11-27; links per entry). Benchmarks are the vendors' own, on their own harnesses,
so they say which models are worth trying, not which one wins on your work: only your eval says that.

A model not listed still works where its family is known (``family_of``); otherwise it serves
without tool calling and the agent is told so.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

SERVE_VLLM = "0.34.0"
"""The vLLM every self-hosted path serves and samples with: Modal's serve and loop images, the RunPod image tag
(``vllm/vllm-openai:v<this>``), the TRL framework image and the ``students`` tool. vllm 0.34.0 pins torch 2.14.0
and transformers >=5.16.1,<5.23 (its PyPI metadata, read 2026-12-08); trl 1.19.0 supports vllm >=0.23,<0.35.
Bump it here, then ``TRANSFORMERS`` and ``TORCH`` in ``backends/opentrain_modal.py`` to what it pins."""

SELF_HOSTED = ("modal", "runpod", "local")
"""Trainers whose trained model OpenTrain serves itself, with vLLM ``SERVE_VLLM``."""


@dataclass(frozen=True)
class Model:
    id: str
    """Hugging Face id."""
    label: str
    tier: str
    """``small`` (cheap to run, up to ~10B active), ``mid`` (~25-35B), ``large`` (MoE above 100B total)."""
    total_b: float
    active_b: float
    tool_parser: str | None
    reasoning_parser: str | None = None
    min_vllm: str = "0.21.0"
    """The oldest vLLM that serves it with working tool calls: a self-hosted trainer refuses the model when this
    is above ``SERVE_VLLM``."""
    trainers: tuple[str, ...] = ("modal", "runpod")
    """Where OpenTrain can tune it. ``tinker`` uses Tinker's hosted LoRA; ``modal``/``runpod`` LoRA on
    one GPU with PEFT and serve with vLLM."""
    context: int = 32768
    """What OpenTrain serves and trains it at for coding work (traces are long)."""
    license: str = "apache-2.0"
    coding: str = ""
    """Vendor-reported coding numbers, quoted with the harness where known."""
    notes: str = ""
    source: str = ""
    tinker_id: str | None = None
    serve_args: tuple[str, ...] = field(default_factory=tuple)

    def public(self) -> dict[str, Any]:
        return {"id": self.id, "label": self.label, "tier": self.tier, "params": self.params(),
                "trainers": list(self.trainers), "tool_calling": bool(self.tool_parser), "context": self.context,
                "license": self.license, "coding": self.coding, "notes": self.notes, "source": self.source}

    def params(self) -> str:
        if self.active_b < self.total_b:
            return f"{self.total_b:g}B total, {self.active_b:g}B active"
        return f"{self.total_b:g}B"


CATALOG: tuple[Model, ...] = (
    # ---- small: cheap to serve, the default students
    Model("thinkingmachines/Inkling-2-Mini", "Inkling 2 Mini", "small", 26.4, 5.4, "inkling", "inkling",
          min_vllm="0.35.0", trainers=("tinker",), context=65536,
          coding="SWE-bench Verified 79.2% (bash only), Terminal-Bench 2.1 71.6% (vendor)",
          notes="Looped MoE (middle layers run three times). Tinker: $0.75/M train tokens at 64K context, $1.50/M "
                "at 256K; free (rate-limited, 64K) as thinkingmachines/Inkling-2-Mini:peft:65536:free. Serving it "
                "yourself needs a vLLM nightly, so OpenTrain trains and serves it on Tinker.",
          source="https://thinkingmachines.ai/model-card/inkling-2-mini/", tinker_id="thinkingmachines/Inkling-2-Mini"),
    Model("Qwen/Qwen3.5-4B", "Qwen3.5 4B", "small", 4, 4, "qwen3_coder", "qwen3",
          trainers=("modal", "runpod", "tinker"), context=65536,  # native 262144; 64K fits agent evals' long turns
          notes="Cheapest self-hosted student; trains on one L40S.",
          source="https://recipes.vllm.ai/Qwen/Qwen3.5-4B.md", tinker_id="Qwen/Qwen3.5-4B"),
    Model("Qwen/Qwen3.5-9B", "Qwen3.5 9B", "small", 9, 9, "qwen3_coder", "qwen3",
          trainers=("modal", "runpod", "tinker"), context=32768,
          notes="More headroom on real repos than 4B at about twice the cost.",
          source="https://recipes.vllm.ai/Qwen/Qwen3.5-9B.md", tinker_id="Qwen/Qwen3.5-9B"),
    Model("google/gemma-4-E4B-it", "Gemma 4 E4B", "small", 8, 4.5, "gemma4", "gemma4", min_vllm="0.22.0",
          trainers=("modal", "runpod"), context=32768,
          notes="Not on Tinker. Gemma 4 needs vLLM 0.19+ and transformers 5.5+, its tool parser vLLM 0.22+.",
          source="https://docs.vllm.ai/projects/recipes/en/stable/Google/Gemma4.html"),
    # ---- mid: when small models fall short on your repos
    Model("Qwen/Qwen3.8-27B", "Qwen3.8 27B", "mid", 27, 27, "qwen3_coder", "qwen3", min_vllm="0.17.0",
          trainers=("tinker", "modal", "runpod"), context=65536,
          coding="SWE-bench Pro 61.7, Terminal-Bench 2.1 73.0 (vendor, Claude Code harness)",
          notes="Dense, vision. Tinker $4.10/M train tokens; on Modal LoRA fits one H200.",
          source="https://recipes.vllm.ai/Qwen/Qwen3.8-27B", tinker_id="Qwen/Qwen3.8-27B"),
    Model("Qwen/Qwen3.6-35B-A3B", "Qwen3.6 35B-A3B", "mid", 35, 3, "qwen3_coder", "qwen3",
          trainers=("tinker", "modal", "runpod"), context=65536,
          coding="SWE-bench Verified 73.4% (secondary source)",
          notes="MoE with 3B active: fast and cheap to serve for its size. Tinker $1.18/M train tokens.",
          source="https://huggingface.co/Qwen/Qwen3.6-35B-A3B", tinker_id="Qwen/Qwen3.6-35B-A3B"),
    Model("google/gemma-4-31B-it", "Gemma 4 31B", "mid", 31, 31, "gemma4", "gemma4", min_vllm="0.22.0",
          trainers=("modal", "runpod"), context=32768, notes="Not on Tinker; needs an 80 GB GPU to serve.",
          source="https://docs.vllm.ai/projects/recipes/en/stable/Google/Gemma4.html"),
    # ---- large MoE: Tinker only (serving them yourself takes several big GPUs)
    Model("thinkingmachines/Inkling-Small", "Inkling Small", "large", 276, 12, "inkling", "inkling",
          min_vllm="0.26.0", trainers=("tinker",), context=65536,
          coding="SWE-bench Verified 80.2% (bash only, vendor)",
          notes="Tinker $1.73/M train tokens. Serving it yourself needs 180 GB+ of GPU memory.",
          source="https://thinkingmachines.ai/news/inkling-small/", tinker_id="thinkingmachines/Inkling-Small"),
    Model("thinkingmachines/Inkling-2-Small", "Inkling 2 Small", "large", 594, 17, "inkling", "inkling",
          min_vllm="0.26.0", trainers=("tinker",), context=65536, notes="Tinker $1.50/M train tokens.",
          source="https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/",
          tinker_id="thinkingmachines/Inkling-2-Small"),
)

BY_ID = {m.id: m for m in CATALOG}

# Families for models not in the catalog: (pattern on the HF id, tool parser, reasoning parser).
_FAMILIES = (
    (r"qwen3\.[5-9]|qwen3-coder|qwen3\.\d+-\d", "qwen3_coder", "qwen3"),
    (r"qwen3", "hermes", "qwen3"),
    (r"qwen2\.5", "hermes", None),
    (r"gemma-?4", "gemma4", "gemma4"),
    (r"inkling", "inkling", "inkling"),
    (r"llama-?3", "llama3_json", None),
    (r"mistral|devstral", "mistral", None),
    (r"gpt-oss", "openai", "openai_gptoss"),
)


def get(model_id: str) -> Model | None:
    return BY_ID.get(model_id)


def family_of(model_id: str) -> tuple[str | None, str | None]:
    """(tool parser, reasoning parser) for a model, from the catalog or its family."""
    m = BY_ID.get(model_id)
    if m:
        return m.tool_parser, m.reasoning_parser
    low = model_id.lower()
    for pat, tool, reason in _FAMILIES:
        if re.search(pat, low):
            return tool, reason
    return None, None


def vllm_tool_args(model_id: str) -> list[str]:
    """The ``vllm serve`` flags that turn the model's tool calls into OpenAI tool calls. A reasoning model is
    served with thinking off by default (``request_extra``'s reason): clients that cannot send
    ``chat_template_kwargs`` per request, such as pi in a container, otherwise get the template's default,
    thinking on, and are scored differently from how the student is trained."""
    tool, reason = family_of(model_id)
    out = ["--enable-auto-tool-choice", "--tool-call-parser", tool] if tool else []
    if reason:
        out += ["--reasoning-parser", reason, "--default-chat-template-kwargs", '{"enable_thinking": false}']
    return out


def request_extra(model_id: str, thinking: bool = False) -> dict[str, Any]:
    """Chat-request fields for this model on vLLM. Reasoning models run with thinking off unless asked:
    the coding student is trained on transcripts without a thinking block (the teacher's passes, the
    person's traces), so it is served and scored the same way, before and after training."""
    _, reason = family_of(model_id)
    return {"chat_template_kwargs": {"enable_thinking": bool(thinking)}} if reason else {}


def serve_context(model_id: str) -> int:
    m = BY_ID.get(model_id)
    return m.context if m else 32768


def trainers_for(model_id: str) -> tuple[str, ...]:
    m = BY_ID.get(model_id)
    return m.trainers if m else ("modal", "runpod")


def version_tuple(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", v)[:3])


def serves_here(model_id: str) -> bool:
    """Whether OpenTrain's pinned vLLM (``SERVE_VLLM``) serves this model with its tool calls."""
    m = BY_ID.get(model_id)
    return not m or version_tuple(m.min_vllm) <= version_tuple(SERVE_VLLM)


def refusal(model_id: str, trainer: str) -> str | None:
    """Why ``trainer`` cannot train (and then serve) ``model_id``, or None. Only catalog models on the trainers
    the catalog speaks for are checked: a model it does not know runs wherever its family works."""
    m = BY_ID.get(model_id)
    if not m or trainer not in ("modal", "runpod", "tinker"):
        return None
    if trainer not in m.trainers:
        return f"{m.label} trains on {', '.join(m.trainers)}, not {trainer}"
    if trainer in SELF_HOSTED and not serves_here(model_id):
        return (f"{m.label} needs vLLM {m.min_vllm} or newer to serve with tool calls; OpenTrain's {trainer} "
                f"images run vLLM {SERVE_VLLM}")
    return None


LORA_RANKS = (8, 16, 32, 64, 128, 256, 512)
RUNTIME_MAX_LORAS = 4
"""Adapters a runtime-loading server holds in one batch (Before and After of a run, with room to spare)."""
RUNTIME_MAX_RANK = 64
"""The largest adapter rank a runtime-loading server takes; OpenTrain trains rank 32 by default."""


def runtime_adapter_env(adapters_dir: str) -> dict[str, str]:
    """The vLLM settings that load an adapter by name from ``adapters_dir/<name>`` on its first request
    (vLLM's ``lora_filesystem_resolver``; it checks the adapter's base model against the one served)."""
    return {"VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True", "VLLM_LORA_RESOLVER_CACHE_DIR": adapters_dir}


def serve_command(model_id: str, *, adapters: dict[str, tuple[str, int]] | None = None, host: str = "0.0.0.0",
                  port: int = 8000, max_len: int | None = None, eager: bool = False,
                  served_name: str = "base", runtime_adapters: bool = False) -> list[str]:
    """The ``vllm serve`` command every self-hosted server runs (Modal, RunPod, this machine), so a model is
    served the same way wherever it runs: its tool-call and reasoning parsers with thinking off by default
    (``vllm_tool_args``), its context, vLLM's generation defaults rather than the model's, and each adapter
    ``{name: (path, rank)}`` under its name, ``--max-lora-rank`` rounded up to a size vLLM accepts. The API
    key is not part of it: each place adds ``--api-key`` from its own secret.

    ``runtime_adapters``: no adapter is named at start; the server loads any adapter by name on its first request
    (vLLM's filesystem resolver, ``RUNTIME_ADAPTER_ENV``), so a newly trained model never needs a new server."""
    cmd = ["vllm", "serve", model_id, "--served-model-name", served_name, "--host", host, "--port", str(port),
           "--max-model-len", str(max_len or serve_context(model_id)), "--generation-config", "vllm",
           "--enable-prefix-caching"]  # asked by name: vLLM leaves it off for some hybrid models (Qwen3.5)
    if eager:  # skips CUDA graphs: starts faster, generates slower
        cmd.append("--enforce-eager")
    cmd += vllm_tool_args(model_id)
    if runtime_adapters:
        cmd += ["--enable-lora", "--max-loras", str(RUNTIME_MAX_LORAS), "--max-lora-rank", str(RUNTIME_MAX_RANK)]
    elif adapters:
        top = max(int(rank) for _, rank in adapters.values())
        rank = next((r for r in LORA_RANKS if r >= top), LORA_RANKS[-1])
        cmd += ["--enable-lora", "--max-loras", str(min(8, len(adapters))), "--max-lora-rank", str(rank),
                "--lora-modules", *[f"{name}={path}" for name, (path, _) in adapters.items()]]
    return cmd

