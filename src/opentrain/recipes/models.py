"""The models OpenTrain knows how to train and serve, and what each needs.

Picking a student model should pick a working setup: which trainers can tune it, the vLLM flags
that make its tool calls come back as tool calls (a coding agent is useless without them), how long
a context to serve, and roughly what it costs. Facts here come from each model's card and vLLM
recipe (read 2026-11-27; links per entry). Benchmarks are the vendors' own, on their own harnesses,
so they say which models are worth trying, not which one wins on your work: only your eval says that.

A model not listed still works where its family is known (``family_of``); otherwise it serves
without tool calling and the agent is told so. Any Hugging Face model is read from the Hub itself (``resolve``:
its config.json and model info, cached under the OpenTrain home), so the tables are hints, not the limit.
"""

from __future__ import annotations

import contextlib
import contextvars
import datetime
import hashlib
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any

SERVE_VLLM = "0.34.0"
"""The vLLM every self-hosted path serves and samples with: Modal's serve and loop images, the RunPod image tag
(``vllm/vllm-openai:v<this>``), the TRL framework image and the ``students`` tool. vllm 0.34.0 pins torch 2.14.0
and transformers >=5.16.1,<5.23 (its PyPI metadata, read 2026-12-08); trl 1.19.0 supports vllm >=0.23,<0.35.
Bump it here, then ``TRANSFORMERS`` and ``TORCH`` in ``backends/opentrain_modal.py`` to what it pins."""

SELF_HOSTED = ("modal", "runpod", "colab", "local")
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
          source="https://thinkingmachines.ai/model-card/inkling-2-mini/"),
    Model("Qwen/Qwen3.5-4B", "Qwen3.5 4B", "small", 4, 4, "qwen3_coder", "qwen3",
          trainers=("modal", "runpod", "tinker"), context=65536,  # native 262144; 64K fits agent evals' long turns
          notes="Cheapest self-hosted student; trains on one L40S.",
          source="https://recipes.vllm.ai/Qwen/Qwen3.5-4B.md"),
    Model("Qwen/Qwen3.5-9B", "Qwen3.5 9B", "small", 9, 9, "qwen3_coder", "qwen3",
          trainers=("modal", "runpod", "tinker"), context=32768,
          notes="More headroom on real repos than 4B at about twice the cost.",
          source="https://recipes.vllm.ai/Qwen/Qwen3.5-9B.md"),
    Model("google/gemma-4-E4B-it", "Gemma 4 E4B", "small", 8, 4.5, "gemma4", "gemma4", min_vllm="0.22.0",
          trainers=("modal", "runpod"), context=32768,
          notes="Not on Tinker. Gemma 4 needs vLLM 0.19+ and transformers 5.5+, its tool parser vLLM 0.22+.",
          source="https://docs.vllm.ai/projects/recipes/en/stable/Google/Gemma4.html"),
    # ---- mid: when small models fall short on your repos
    Model("Qwen/Qwen3.8-27B", "Qwen3.8 27B", "mid", 27, 27, "qwen3_coder", "qwen3", min_vllm="0.17.0",
          trainers=("tinker", "modal", "runpod"), context=65536,
          coding="SWE-bench Pro 61.7, Terminal-Bench 2.1 73.0 (vendor, Claude Code harness)",
          notes="Dense, vision. Tinker $4.10/M train tokens; on Modal LoRA fits one H200.",
          source="https://recipes.vllm.ai/Qwen/Qwen3.8-27B"),
    Model("Qwen/Qwen3.6-35B-A3B", "Qwen3.6 35B-A3B", "mid", 35, 3, "qwen3_coder", "qwen3",
          trainers=("tinker", "modal", "runpod"), context=65536,
          coding="SWE-bench Verified 73.4% (secondary source)",
          notes="MoE with 3B active: fast and cheap to serve for its size. Tinker $1.18/M train tokens.",
          source="https://huggingface.co/Qwen/Qwen3.6-35B-A3B"),
    Model("google/gemma-4-31B-it", "Gemma 4 31B", "mid", 31, 31, "gemma4", "gemma4", min_vllm="0.22.0",
          trainers=("modal", "runpod"), context=32768, notes="Not on Tinker; needs an 80 GB GPU to serve.",
          source="https://docs.vllm.ai/projects/recipes/en/stable/Google/Gemma4.html"),
    # ---- large MoE: Tinker only (serving them yourself takes several big GPUs)
    Model("thinkingmachines/Inkling-Small", "Inkling Small", "large", 276, 12, "inkling", "inkling",
          min_vllm="0.26.0", trainers=("tinker",), context=65536,
          coding="SWE-bench Verified 80.2% (bash only, vendor)",
          notes="Tinker $1.73/M train tokens. Serving it yourself needs 180 GB+ of GPU memory.",
          source="https://thinkingmachines.ai/news/inkling-small/"),
    Model("thinkingmachines/Inkling-2-Small", "Inkling 2 Small", "large", 594, 17, "inkling", "inkling",
          min_vllm="0.26.0", trainers=("tinker",), context=65536, notes="Tinker $1.50/M train tokens.",
          source="https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/"),
)

BY_ID = {m.id: m for m in CATALOG}

# Families for models not in the catalog: (pattern on the HF id, tool parser, reasoning parser). vLLM names its
# parsers per family; a model whose chat template was read (``resolve``) is checked against it (``family_of``).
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


TEMPLATE_MARKS = ("tools", "<tool_call>", "<function=", "[TOOL_CALLS]", "<|python_tag|>", "<｜tool▁calls▁begin｜>",
                  "<think>", "enable_thinking")
"""What ``resolve`` records of a chat template (``template_marks``): whether it takes tools and in which format, whether
it writes a think block, and whether it has a thinking switch."""
_TOOL_MARKS = (("<function=", "qwen3_coder"), ("<tool_call>", "hermes"), ("[TOOL_CALLS]", "mistral"),
               ("<|python_tag|>", "llama3_json"), ("<｜tool▁calls▁begin｜>", "deepseek_v3"))
"""A template's tool-call format -> vLLM's parser for it (first match: Qwen3.5's XML calls sit in ``<tool_call>``)."""
GENERIC_REASONING = "deepseek_r1"
"""vLLM's parser for a ``<think>...</think>`` block, for a model whose family has no parser of its own."""

LM_TASKS = ("text-generation", "image-text-to-text")


def trains_as_lm(facts: dict[str, Any] | None) -> bool | None:
    """Whether a model is a language model the built-in loops load (``AutoModelForCausalLM``, or the image-text class
    for a vision-language model), from its architecture class, else the Hub's task tag. Decoder rerankers
    (Qwen3-Reranker: ``Qwen3ForCausalLM``, tagged text-ranking) are; Whisper, encoders and classifiers are not. None:
    nothing is known."""
    f = facts or {}
    arch = str(f.get("architecture") or "")
    if arch:
        if arch.endswith(("ForCausalLM", "LMHeadModel")):
            return True
        return arch.endswith("ForConditionalGeneration") and bool(f.get("vision"))
    if f.get("pipeline"):
        return f["pipeline"] in LM_TASKS
    return None


def _override(name: str) -> str | None:
    """The ``serve_<name>`` setting (a parser for a model none is known for; ``none`` turns it off), or None."""
    try:
        from opentrain.kernel import settings

        return settings.get(f"serve_{name}")
    except Exception:  # noqa: BLE001 - outside OpenTrain's own process there is no setting
        return None


def parsers(model_id: str) -> dict[str, Any]:
    """The model's vLLM tool-call and reasoning parsers and where each came from (``basis``): the catalog, the
    ``serve_tool_parser`` / ``serve_reasoning_parser`` settings, its chat template as ``resolve`` read it (checked
    against its family's parser names), or, for a model whose template was never read, its family by name.
    None: no parser is known, and the model serves without one (``serving_note`` says so)."""
    base = model_id.split(":")[0]
    m = BY_ID.get(base)
    if m:
        return {"tool": m.tool_parser, "reasoning": m.reasoning_parser, "basis": "the catalog"}
    low = base.lower()
    tool, reason = next(((t, r) for pat, t, r in _FAMILIES if re.search(pat, low)), (None, None))
    seen = cached(base) or {}
    marks = seen.get("template_marks")
    if trains_as_lm(seen) is False:
        tool, reason, basis = None, None, f"its architecture ({seen.get('architecture') or seen.get('pipeline')})"
    elif marks is not None:
        found = next((p for mark, p in _TOOL_MARKS if mark in marks), None)
        tool = found or (tool if "tools" in marks else None)
        reason = (reason or GENERIC_REASONING) if "<think>" in marks else None
        basis = "its chat template"
    else:
        basis = "its family, by name (its chat template was not read)" if tool or reason else "nothing known"
    out = {"tool": tool, "reasoning": reason, "basis": basis}
    for key in ("tool", "reasoning"):
        if (said := _override(f"{key}_parser")) is not None:
            out[key] = None if str(said).lower() in ("", "none", "off") else str(said)
            out["basis"] += f"; {key} parser set by serve_{key}_parser"
    return out


def family_of(model_id: str) -> tuple[str | None, str | None]:
    """(tool parser, reasoning parser) for a model (``parsers``)."""
    p = parsers(model_id)
    return p["tool"], p["reasoning"]


def serving_note(model_id: str) -> str:
    """How the model is served, for the agent: its parsers and where they came from, and what is missing."""
    p = parsers(model_id)
    bits = [f"tool calls parsed with {p['tool']}" if p["tool"] else
            "no tool-call parser known: it serves without tool calling (the setting serve_tool_parser names one)",
            f"reasoning parsed with {p['reasoning']}" if p["reasoning"] else "no reasoning parser"]
    if p["reasoning"] and not thinks(model_id):
        bits.append("no thinking switch")
    return f"{'; '.join(bits)} ({p['basis']})"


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


def thinks(model_id: str) -> bool:
    """Whether the model's chat template has a thinking switch that changes what it renders (hybrid models:
    Qwen3, Qwen3.5+, Gemma 4, Inkling). Read from the template when ``resolve`` read it (``enable_thinking`` in
    it); else, for the catalog and a model never read, by name: a reasoning parser and not an Instruct-only
    release (Qwen3-*-Instruct-2507). Where it does not think, the thinking setting is a no-op."""
    base = model_id.split(":")[0]
    _, reason = family_of(base)
    marks = None if base in BY_ID else (cached(base) or {}).get("template_marks")
    if marks is not None:
        return bool(reason) and "enable_thinking" in marks
    return bool(reason) and "instruct" not in base.lower()


def thinking_for(model_id: str, asked: bool | None) -> bool | None:
    """THE thinking setting of a model on a task, decided once and carried to training, evals, RL sampling and
    serving: the dataset's ``inference.thinking`` (set before its held-out rows are sealed and scored), else
    off. Off is the default for hybrid models because most post-training targets are short answers (labels,
    extraction, tool calls), where thinking costs tokens and, under an eval's ``max_tokens``, often truncates
    the answer; a reasoning task opts in with ``inference.thinking`` and a larger ``max_tokens``. None for a
    model that does not think: the setting is a no-op there and is recorded as such."""
    if not thinks(model_id):
        return None
    return bool(asked)


def chat_template_kwargs(model_id: str, thinking: bool | None) -> dict[str, Any]:
    """The chat-template switches every renderer of ``model_id`` gets for this thinking setting: TRL rows'
    ``chat_template_kwargs``, OpenTrain's own loop, the Tinker HF fallback, batched evals and every request to
    a served version. Empty for a model whose template has no switch."""
    _, reason = family_of(model_id)
    if not reason:
        return {}
    return {"enable_thinking": bool(thinking_for(model_id, thinking))}


def spec_template_kwargs(spec: Any) -> dict[str, Any]:
    """``chat_template_kwargs`` for a training run (a ``TrainSpec``): its base model and ``extra.thinking``."""
    return chat_template_kwargs(spec.base_model, (spec.extra or {}).get("thinking"))


def describe_thinking(model_id: str, thinking: bool | None) -> str:
    t = thinking_for(model_id, thinking)
    return "n/a (the model does not think)" if t is None else ("on" if t else "off")


def request_extra(model_id: str, thinking: bool | None = False) -> dict[str, Any]:
    """Chat-request fields for this model on vLLM (``chat_template_kwargs``, ``stop_token_ids``). Reasoning models run
    with thinking off unless asked: a version is served with the thinking setting it was trained and scored with
    (``version_thinking``); the coding student is trained on transcripts without a thinking block. A model whose
    tokenizer does not stop at its own turn end (base models) stops there too (``turn_end_ids``)."""
    kw = chat_template_kwargs(model_id, thinking)
    stops = turn_end_ids(model_id)
    return {**({"chat_template_kwargs": kw} if kw else {}), **({"stop_token_ids": stops} if stops else {})}


def turn_end_ids(model_id: str) -> list[int]:
    """The token the model's chat template ends a turn with, when its tokenizer's end token is another one (a base
    model ends text, not turns): read once from the Hub's tokenizer_config.json and cached. ``[]`` when they are
    the same, or nothing could be read."""
    from opentrain.recipes.backends.gpu_train import turn_end

    model_id = (model_id or "").split(":")[0].strip().strip("/")
    if not model_id or "/" not in model_id:
        return []
    path = _cache(model_id, "turn_end")
    if path.is_file():
        try:
            return list(json.loads(path.read_text()))
        except ValueError:
            pass
    try:
        cfg = _fetch(f"{HF}/{urllib.parse.quote(model_id, safe='/')}/resolve/main/tokenizer_config.json")
    except (urllib.error.HTTPError, OSError, ValueError):
        return []
    added = (cfg or {}).get("added_tokens_decoder") or {}
    specials = {int(i): str(t.get("content") or "") for i, t in added.items() if isinstance(t, dict) and t.get("special")}
    eos = cfg.get("eos_token")
    eos = eos.get("content") if isinstance(eos, dict) else eos
    eos_ids = {i for i, t in specials.items() if t == eos}
    out = turn_end(template_text(model_id, cfg) or "", specials, eos_ids)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return out


def turn_end_row(model_id: str) -> dict[str, Any] | None:
    """Whether the model's chat-template turn-end token has an untrained output row (``gpu_train.measure_turn_end``:
    its norm against the vocabulary's median, and whether it is a copy of a never-used row), measured from the Hub
    without downloading the model: the safetensors index and header, then HTTP range reads of only the rows it
    needs. Cached like ``turn_end_ids``. None when the template has no turn-end token or nothing could be read."""
    from opentrain.recipes.backends import gpu_train

    model_id = (model_id or "").split(":")[0].strip().strip("/")
    if not model_id or "/" not in model_id:
        return None
    path = _cache(model_id, "turn_end_row")
    if path.is_file():
        try:
            return json.loads(path.read_text()) or None
        except ValueError:
            pass
    try:
        cfg = _fetch(f"{HF}/{urllib.parse.quote(model_id, safe='/')}/resolve/main/tokenizer_config.json")
    except (urllib.error.HTTPError, OSError, ValueError):
        return None
    added = (cfg or {}).get("added_tokens_decoder") or {}
    specials = {int(i): str(t.get("content") or "") for i, t in added.items() if isinstance(t, dict) and t.get("special")}
    eos = cfg.get("eos_token")
    eos = eos.get("content") if isinstance(eos, dict) else eos
    turn = gpu_train.turn_end(template_text(model_id, cfg) or "", specials, set())
    facts = {"specials": specials, "eos": next((i for i, t in specials.items() if t == eos), None),
             "turn_end": turn[0] if turn else None, "regular": min((int(i) for i in added), default=0)}
    try:
        get_json, get_bytes = gpu_train.hub_reader(model_id)
        out = gpu_train.measure_turn_end(facts, get_json=get_json, get_bytes=get_bytes)
    except (OSError, ValueError, KeyError, IndexError) as exc:  # unreachable, or a checkpoint it cannot read
        if isinstance(exc, OSError):
            return None  # not cached: the next look tries again
        out = None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out or {}))
    return out


def turn_end_fact(model_id: str, trainer: str | None = None) -> str | None:
    """One line for the agent when the base model's turn-end row is untrained (``turn_end_row``), else None: what
    was measured and the two known fixes, for scripts that train it their own way. Only for a self-hosted trainer
    (``trainer``: None means unknown, so checked), whose loops apply the eos fix and read the Hub's checkpoint."""
    if trainer is not None and trainer not in SELF_HOSTED:
        return None
    try:
        v = turn_end_row(model_id)
    except Exception:  # noqa: BLE001 - a fact beside a result, never the reason it fails
        return None
    from opentrain.recipes.backends.gpu_train import turn_end_note

    note = turn_end_note(v)
    if not note:
        return None
    fixes = (f"`run dataset` ends answers' targets on {v['eos']} instead; a script must do the same, or train that "
             "row" if v.get("eos_trained") else "a script must train that row")
    return (f"Measured: {note[0].upper()}{note[1:]}, so LoRA alone rarely learns to emit it and generations run "
            f"on to max tokens. {fixes} (e.g. PEFT trainable tokens; vLLM then needs merged weights). Check a few "
            "generations stop before a long run.")


def version_thinking(version: Any) -> bool | None:
    """The thinking setting a version was trained and scored with (``serving["thinking"]``, recorded when its
    training job ended), as ``thinking_for`` gives it. Versions from before it was recorded: off."""
    s = getattr(version, "serving", None) or {}
    return thinking_for(getattr(version, "base_model", "") or "", s.get("thinking"))


SERVE_CONTEXT = 32768
"""The longest context a server allows by default (``--max-model-len``): agent traces are long."""


def serve_context(model_id: str) -> int:
    """``--max-model-len`` for a model: the catalog's, else ``SERVE_CONTEXT`` or the model's own maximum when that
    is shorter (what the Hub's config.json says, as ``resolve`` read it): vLLM refuses to start past it (Llama-2
    4k, Gemma-2 8k). A model never read from the Hub gets ``SERVE_CONTEXT``. The ``serve_max_model_len`` setting
    overrides both."""
    base = model_id.split(":")[0]
    m = BY_ID.get(base)
    if m:
        return m.context
    own = (cached(base) or {}).get("context")
    return min(SERVE_CONTEXT, int(own)) if isinstance(own, int) and own > 0 else SERVE_CONTEXT


def look_up(model_id: str) -> dict[str, Any]:
    """What the Hub says about a model (``resolve``), or what was cached, or {} when the Hub cannot answer: for a
    step about to use the facts (a deploy, an eval) that must not fail because the Hub is down."""
    base = model_id.split(":")[0]
    if base in BY_ID:
        return {}
    try:
        return resolve(base)
    except (OSError, ValueError):
        return cached(base) or {}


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


def serve_command(model_id: str, *, adapters: dict[str, tuple[str, int]] | None = None, host: str = "0.0.0.0",
                  port: int = 8000, max_len: int | None = None, eager: bool = False,
                  served_name: str = "base", runtime_adapters: bool = False, tensor_parallel: int = 1) -> list[str]:
    """The ``vllm serve`` command every self-hosted server runs (Modal, RunPod, this machine), so a model is
    served the same way wherever it runs: its tool-call and reasoning parsers with thinking off by default
    (``vllm_tool_args``), its context, vLLM's generation defaults rather than the model's, and each adapter
    ``{name: (path, rank)}`` under its name, ``--max-lora-rank`` rounded up to a size vLLM accepts. The API
    key is not part of it: each place adds ``--api-key`` from its own secret.

    ``tensor_parallel``: GPUs the server splits the model over.

    ``runtime_adapters``: no adapter is named at start; the server loads any adapter by name on its first request
    (vLLM's filesystem resolver, set up by ``opentrain_modal._runtime_adapter_env``), so a newly trained model never needs a new server."""
    cmd = ["vllm", "serve", model_id, "--served-model-name", served_name, "--host", host, "--port", str(port),
           "--max-model-len", str(max_len or serve_context(model_id)), "--generation-config", "vllm",
           "--enable-prefix-caching"]  # asked by name: vLLM leaves it off for some hybrid models (Qwen3.5)
    if eager:  # skips CUDA graphs: starts faster, generates slower
        cmd.append("--enforce-eager")
    if tensor_parallel > 1:  # a model that one GPU does not hold, split over several (``modal_backend.serve_fit``)
        cmd += ["--tensor-parallel-size", str(tensor_parallel)]
    cmd += vllm_tool_args(model_id)
    if runtime_adapters:
        cmd += ["--enable-lora", "--max-loras", str(RUNTIME_MAX_LORAS), "--max-lora-rank", str(RUNTIME_MAX_RANK)]
    elif adapters:
        top = max(int(rank) for _, rank in adapters.values())
        rank = next((r for r in LORA_RANKS if r >= top), LORA_RANKS[-1])
        cmd += ["--enable-lora", "--max-loras", str(min(8, len(adapters))), "--max-lora-rank", str(rank),
                "--lora-modules", *[f"{name}={path}" for name, (path, _) in adapters.items()]]
    return cmd



# ---------------------------------------------------------------------------- any model on the Hub

HF = "https://huggingface.co"


class ModelNotFound(ValueError):
    """The Hub says there is no such model (or it is private or gated and no token can see it)."""


def _cache(model_id: str, kind: str = "models"):
    from opentrain.kernel.home import home

    return home() / "cache" / kind / (model_id.replace("/", "__") + ".json")


def _fetch_text(url: str, timeout: float = 15) -> str:
    """GET a text file from the Hub (``_fetch``'s headers)."""
    headers = {"User-Agent": "opentrain"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as r:  # noqa: S310
        return r.read().decode()


def template_text(model_id: str, tokenizer_config: dict[str, Any] | None = None) -> str | None:
    """The model's chat template as the libraries render it: the ``chat_template`` key of tokenizer_config.json (a
    string, or named templates joined), else the repo's ``chat_template.jinja``. ``tokenizer_config``: that file
    when already read. ``""`` when the repo has neither; None when neither could be read."""
    q = urllib.parse.quote((model_id or "").split(":")[0].strip().strip("/"), safe="/")
    if tokenizer_config is None:
        try:
            tokenizer_config = _fetch(f"{HF}/{q}/resolve/main/tokenizer_config.json")
        except (OSError, ValueError):
            tokenizer_config = None
    t = (tokenizer_config or {}).get("chat_template")
    if isinstance(t, list):  # several named templates
        t = " ".join(str(x.get("template", "")) for x in t if isinstance(x, dict))
    if t:
        return str(t)
    try:
        return _fetch_text(f"{HF}/{q}/resolve/main/chat_template.jinja")
    except urllib.error.HTTPError as exc:
        return "" if exc.code == 404 and tokenizer_config is not None else None
    except OSError:
        return None


def _fetch(url: str, timeout: float = 15) -> Any:
    """GET JSON from the Hub, with the person's token when they connected one (gated models need it).
    ``urllib.error.HTTPError`` for an answer, ``OSError`` when the Hub cannot be reached."""
    return json.loads(_fetch_text(url, timeout))


_SERVED_BYTES = {"F64": 2, "F32": 2, "BF16": 2, "F16": 2, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1, "I64": 8,
                 "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}
"""Bytes per stored parameter once vLLM loads it, by safetensors dtype: float32 checkpoints are served in 16 bits;
quantized ones keep their packed integers."""


_WEIGHT_FILE = re.compile(r"^(pytorch_model.*\.bin|.*\.safetensors)$")
"""A checkpoint's weight files at the top of its repo, the ones vLLM and transformers load (not tf_model.h5,
flax_model.msgpack or rust_model.ot, the same weights in other frameworks)."""
_FILE_BYTES = {"float32": 4, "float16": 2, "bfloat16": 2, "float8_e4m3fn": 1, "int8": 1}
"""Bytes a parameter takes in a checkpoint saved in this ``torch_dtype`` (config.json), to count its parameters
from its files' size."""


def _weight_files(q: str, config: dict[str, Any]) -> tuple[float, float | None]:
    """``(bytes served, parameters)`` from the sizes of a repo's weight files as the Hub lists them, for a
    checkpoint the Hub gives no safetensors counts for. Weights saved in float32 are served in 16 bits (as
    ``_SERVED_BYTES``); the parameters follow the config's ``torch_dtype`` (2 bytes each when it says none).
    ``(0, None)`` when the files cannot be listed or none is a weight file."""
    try:
        files = _fetch(f"{HF}/api/models/{q}?blobs=true").get("siblings") or []
    except (urllib.error.HTTPError, OSError, ValueError, AttributeError):
        return 0, None
    size = sum(int(f.get("size") or 0) for f in files
               if "/" not in f.get("rfilename", "") and _WEIGHT_FILE.match(f.get("rfilename", "")))
    if not size:
        return 0, None
    text = config.get("text_config") or config
    per = _FILE_BYTES.get(str(text.get("torch_dtype") or config.get("torch_dtype") or "").lower(), 2)
    params = size / per
    return params * min(per, 2), params


def resolve(model_id: str, *, refresh: bool = False) -> dict[str, Any]:
    """What the Hub says about a model: architecture, size (billions of parameters, from its safetensors), text or
    vision, context length, whether it has a chat template and whether that template thinks. Cached under the
    OpenTrain home after the first look. Raises ``ModelNotFound`` when the Hub has no such model, ``OSError``
    when it cannot be reached (and nothing is cached)."""
    model_id = model_id.split(":")[0].strip().strip("/")
    path = _cache(model_id)
    old: dict[str, Any] | None = None
    if path.is_file() and not refresh:
        try:
            old = json.loads(path.read_text())
        except ValueError:
            old = None
        if old is not None and "template_sha" in old:
            return old
        # cached before chat_template.jinja was read: read again, the old record if the Hub is out of reach
    q = urllib.parse.quote(model_id, safe="/")
    try:
        info = _fetch(f"{HF}/api/models/{q}")
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403, 404):
            gated = "" if os.environ.get("HF_TOKEN") else " (if it is gated or private: /connect huggingface)"
            raise ModelNotFound(f"Hugging Face has no model {model_id!r}{gated}; check the id, "
                                "e.g. org/model") from None
        if old is not None:
            return old
        raise OSError(f"Hugging Face answered HTTP {exc.code}") from None
    except OSError:
        if old is not None:
            return old
        raise
    try:
        config = _fetch(f"{HF}/{q}/resolve/main/config.json")
    except (urllib.error.HTTPError, OSError, ValueError):
        config = info.get("config") or {}
    text = config.get("text_config") or config
    tok = (info.get("config") or {}).get("tokenizer_config")
    template = template_text(model_id, tok)  # the tokenizer config's key, else chat_template.jinja
    total = (info.get("safetensors") or {}).get("total")
    archs = config.get("architectures") or (info.get("config") or {}).get("architectures") or []
    by_dtype = (info.get("safetensors") or {}).get("parameters") or {}
    weights = sum(int(n) * _SERVED_BYTES.get(str(d).upper(), 2) for d, n in by_dtype.items())
    if not total:  # no safetensors counts (a .bin checkpoint): its weight files' own sizes on the Hub
        weights, total = _weight_files(q, config)
    heads = text.get("num_attention_heads")
    head_dim = text.get("head_dim") or (text["hidden_size"] // heads if heads and text.get("hidden_size") else None)
    out = {"id": info.get("id") or model_id, "architecture": archs[0] if archs else None,
           "model_type": config.get("model_type"),
           "params_b": round(total / 1e9, 2) if total else None,
           "vision": bool(config.get("vision_config")) or info.get("pipeline_tag") == "image-text-to-text",
           "context": text.get("max_position_embeddings"),
           "chat_template": bool(template) if template is not None else None,  # None: could not be read
           "thinking": ("enable_thinking" in template or "<think>" in template) if template else None,
           "template_marks": [k for k in TEMPLATE_MARKS if k in template] if template is not None else None,
           "template_sha": hashlib.sha256(template.encode()).hexdigest()[:16] if template else None,
           "gated": bool(info.get("gated")), "pipeline": info.get("pipeline_tag"),
           # what loading it needs: the transformers it was saved with, and its own code (``auto_map``)
           "transformers_version": config.get("transformers_version"), "custom_code": bool(config.get("auto_map")),
           # what serving it holds in GPU memory: its weights as served, and the KV cache's shape per token
           "weights_gb": round(weights / 1e9, 2) if weights else None, "layers": text.get("num_hidden_layers"),
           "kv_heads": text.get("num_key_value_heads") or heads, "head_dim": head_dim}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    return out


SEARCH_TASKS = ("text-generation", "image-text-to-text")
"""What the Hub calls the models OpenTrain post-trains: language models, and the ones that also read images."""

KINDS = {
    "language": SEARCH_TASKS,
    "ranking": ("text-ranking", "sentence-similarity", "text-classification"),
    "embedding": ("feature-extraction", "sentence-similarity"),
    "classification": ("text-classification", "token-classification", "zero-shot-classification"),
    "speech": ("automatic-speech-recognition", "text-to-speech", "audio-classification"),
    "vision": ("image-text-to-text", "image-classification", "object-detection", "image-feature-extraction"),
}
"""Kinds of model a search can ask for, as the Hub's task tags: a reranker, an encoder, a speech or a vision model
can fit a goal better than a language model. Only language models train on OpenTrain's built-in loops; the others
train through a custom recipe."""


_QUANT_NAME = re.compile(r"(?:^|[-_.])(gguf|awq|gptq|nvfp4|mxfp4|fp8|int4|int8|w4a16|w8a8|exl2|exl3|mlx|bnb|"
                         r"[2-8]bit|[2-8]-bit|q[2-8]_[0-9a-z_]+|iq[1-4]_\w+)(?:$|[-_.])", re.I)
_QUANT_TAGS = {"gguf", "mlx", "awq", "gptq", "exl2", "exl3", "4-bit", "8-bit", "bitsandbytes"}


def _parents(tags: list[str]) -> list[tuple[str, str]]:
    """(relation, parent id) from the Hub's ``base_model:<relation>:<id>`` tags."""
    return [(t.split(":", 2)[1], t.split(":", 2)[2]) for t in tags if t.startswith("base_model:") and t.count(":") >= 2]


def lineage(model_id: str, tags: list[str]) -> dict[str, str]:
    """Where a model comes from, as far as the Hub's ``base_model:<relation>:<id>`` tags and the repo itself show it
    (``of``: the parent). ``quantized``: tagged so, or a quantized format by name or library (GGUF, AWQ, GPTQ, NVFP4,
    EXL2, MLX...), tags or not; ``adapter`` or ``merge``: tagged so; ``finetune``: built on another org's repo;
    ``original``: built by its org on one of its own repos (Qwen/Qwen3-8B on Qwen/Qwen3-8B-Base); ``unknown``: no
    lineage tags, which says nothing about where it came from: a lab's base release and anyone's re-upload look
    alike in tags, so the search reads their weights too (``_trace``)."""
    org = model_id.split("/")[0].lower()
    parents = _parents(tags)
    for rel, parent in parents:
        if rel in ("quantized", "adapter", "merge"):
            return {"kind": rel, "of": parent}
    if _QUANT_NAME.search(model_id.split("/")[-1]) or _QUANT_TAGS & {t.lower() for t in tags}:
        return {"kind": "quantized", **({"of": parents[0][1]} if parents else {})}
    for _rel, parent in parents:
        if parent.split("/")[0].lower() != org:
            return {"kind": "finetune", "of": parent}
    return {"kind": "original", "of": parents[0][1]} if parents else {"kind": "unknown"}


def _each(fn, items, timeout: float) -> dict:
    """``fn`` over ``items`` in parallel: {item: result}, leaving out those that failed or did not finish in time."""
    from concurrent.futures import ThreadPoolExecutor, wait

    items = list(items)
    if not items:
        return {}
    pool = ThreadPoolExecutor(min(16, len(items)))
    jobs = {pool.submit(fn, x): x for x in items}
    done, _ = wait(jobs, timeout=timeout)
    pool.shutdown(wait=False, cancel_futures=True)
    return {jobs[f]: f.result() for f in done if f.exception() is None}


def _repo(model_id: str, timeout: float) -> dict[str, Any]:
    """When a repo was created, its ``base_model`` tags and the sha256 of its top-level safetensors files (cached
    under the OpenTrain home): the Hub stores files by content, so two repos holding one hash hold the same bytes,
    whoever uploaded them."""
    path = _cache(model_id, "repos")
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        pass
    info = _fetch(f"{HF}/api/models/{urllib.parse.quote(model_id, safe='/')}?blobs=true", timeout)
    out = {"created": info.get("createdAt") or "",
           "tags": [t for t in info.get("tags") or [] if t.startswith("base_model:")],
           "sha256": sorted(s["lfs"]["sha256"] for s in info.get("siblings") or []
                            if s["rfilename"].endswith(".safetensors") and "/" not in s["rfilename"] and s.get("lfs"))}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return out


def published(ids: Any, timeout: float = 5) -> dict[str, str]:
    """When each model's repo was made on the Hub (``YYYY-MM-DD``), for the ids the Hub knows, with any provider in
    front of the id (``modal/org/name``) or tag after it dropped. Asked once per model, then cached."""
    if _NO_HUB.get():
        return {}
    hub = {i: "/".join(str(i).split(":")[0].strip("/").split("/")[-2:]) for i in ids}
    got = _each(lambda h: _repo(h, timeout)["created"][:10], {h for h in hub.values() if h.count("/") == 1}, timeout)
    return {i: got[h] for i, h in hub.items() if got.get(h)}


def _trace(rows: list[dict[str, Any]], built: set[tuple[str, str]], timeout: float = 5) -> None:
    """What a row's own tags leave out, read from the repos behind it (rows changed in place). A repo holding every
    one of an earlier repo's safetensors files (one that changed some layers shares the rest), an earlier repo of its
    name on the Hub or of its size among ``rows``, is a ``mirror`` ``of`` the earliest. An original is followed up
    its org's own repos: one that ends on another org's repo, or on a mirror of one, is a ``finetune`` of it
    (allenai/Llama-3.1-Tulu-3-8B, through its DPO and SFT, of meta-llama/Llama-3.1-8B;
    NousResearch/Hermes-2-Pro-Llama-3-8B on NousResearch/Meta-Llama-3-8B, a copy of meta-llama/Meta-Llama-3-8B). An
    untagged repo copied from nowhere earlier that its own org builds on (``base_model:finetune``; ``built``: (org,
    parent) pairs the search already shows) is that org's ``original``.
    Only unknown and original rows are looked at, a few Hub requests each, in parallel; what does not answer within
    ``timeout`` stays as the tags said. A copy whose files differ (re-sharded, re-saved) is not found, nor one whose
    original was renamed and is not among ``rows``."""
    def org(i: str) -> str:
        return i.split("/")[0].lower()

    def name(i: str) -> str:
        return i.split("/")[-1].lower()

    def up(i: str) -> tuple[str, str | None]:  # (the first of its org's repos it builds on, another org's under it)
        for _ in range(4):
            parents = [p for _, p in _parents(_repo(i, timeout)["tags"])]
            if other := next((p for p in parents if org(p) != org(i)), None):
                return i, other
            if not parents:
                break
            i = parents[0]
        return i, None

    traced = [r for r in rows if r["kind"] in ("unknown", "original")]
    ups = _each(up, {r["of"] for r in traced if r["kind"] == "original"}, timeout)
    look = {r["id"] for r in traced} | {i for u in ups.values() for i in u if i}

    def namesakes(n: str) -> list[tuple[str, str]]:
        q = urllib.parse.urlencode([("search", n), ("limit", "100"), ("expand[]", "createdAt")])
        return [(m.get("createdAt") or "", m["id"]) for m in _fetch(f"{HF}/api/models?{q}", timeout)
                if name(m["id"]) == n]

    earlier = {}  # the repos that may hold a repo's bytes before it: of its name (cached: the past stays put)...
    for i in look:
        try:
            earlier[i] = set(json.loads(_cache(i, "older").read_text()))
        except (OSError, ValueError):
            pass
    held = _each(namesakes, {name(i) for i in look - earlier.keys()}, timeout)
    for i in look - earlier.keys():
        same = held.get(name(i)) or []
        if mine := next((c for c, j in same if j.lower() == i.lower()), None):
            earlier[i] = {j for c, j in same if c and c < mine}
            _cache(i, "older").parent.mkdir(parents=True, exist_ok=True)
            _cache(i, "older").write_text(json.dumps(sorted(earlier[i])))
    size = {r["id"]: r["params_b"] for r in rows if r.get("params_b")}
    created = {r["id"]: r["created"] for r in rows if r.get("created")}
    for r in traced:  # ...and, for an untagged row, of its size among the rows (where a renamed original is found)
        if r["kind"] == "unknown" and (i := r["id"]) in earlier and i in size:
            earlier[i] |= {j for j, b in size.items()
                           if j != i and b == size[i] and created.get(j, "~") <= created.get(i, "")}
    repos = _each(lambda i: _repo(i, timeout), {j for i, js in earlier.items() if js for j in (i, *js)}, timeout)

    def copy_of(i: str) -> str | None:
        own = repos.get(i)
        older = sorted((repos[j]["created"], j) for j in earlier.get(i, ()) if own and own["sha256"] and j in repos
                       and repos[j]["created"] < own["created"] and repos[j]["sha256"] == own["sha256"])
        return older[0][1] if older else None

    def first(i: str) -> bool:  # the Hub answered, and no earlier repo holds its bytes
        return i in earlier and (not earlier[i] or all(j in repos for j in earlier[i] | {i})) and not copy_of(i)

    def builds_on(i: str) -> bool:  # cached once it does
        path = _cache(i, "built-on")
        if path.is_file():
            return True
        q = urllib.parse.urlencode([("filter", f"base_model:finetune:{i}"), ("author", i.split("/")[0]),
                                    ("limit", "1")])
        if found := bool(_fetch(f"{HF}/api/models?{q}", timeout)):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("true")
        return found

    own = _each(builds_on, {r["id"] for r in traced if r["kind"] == "unknown" and first(r["id"])
                            and (org(r["id"]), r["id"].lower()) not in built}, timeout)
    for r in traced:
        if src := copy_of(r["id"]):
            r.update(kind="mirror", of=src)
        elif r["kind"] == "original" and r["of"] in ups:
            base, other = ups[r["of"]]
            src = copy_of(other or base) or other or base
            if org(src) != org(r["id"]):
                r.update(kind="finetune", of=src)
        elif r["kind"] == "unknown" and first(r["id"]) and ((org(r["id"]), r["id"].lower()) in built
                                                              or own.get(r["id"])):
            r["kind"] = "original"


def _hub_models(params: list[tuple[str, str]], task: str) -> list[dict]:
    try:
        return _fetch(f"{HF}/api/models?{urllib.parse.urlencode([*params, ('pipeline_tag', task)])}") or []
    except urllib.error.HTTPError as exc:
        raise OSError(f"Hugging Face answered HTTP {exc.code}") from None


def search(query: str = "", *, limit: int = 20, sort: str = "downloads", task: str = "",
           author: str = "", originals: bool = True, failed: list[str] | None = None,
           kind: str = "language") -> list[dict[str, Any]]:
    """Any model on the Hugging Face Hub, not a list written here: ids matching ``query`` (words in the id; empty
    for the most downloaded), with their size, architecture, downloads, whether they are gated and where they come
    from (``lineage``, then ``_trace`` for what the tags leave out). Language models are listed under two Hub tasks
    (Qwen3.5's own releases are image-text-to-text, its GGUF copies text-generation), so both are asked unless
    ``task`` names one, and the lists are merged and ranked together. ``originals``: only models built by their org
    on its own repo (a lab's Instruct release on its Base, or a Base release its org builds on), then repos of unknown
    lineage, labelled so. Off: community fine-tunes, mirrors, quantized copies, adapters and merges too. ``sort``:
    downloads, likes, trending or updated. ``author``: one org (Qwen, meta-llama). Discovery only: whether a model
    trains here is ``support``'s answer. ``OSError`` when the Hub cannot be reached; when one of the Hub tasks fails
    and another answers, the rows of the one that answered, and ``failed`` (a list the caller passes) gets what
    failed."""
    sorts = {"downloads": "downloads", "likes": "likes", "trending": "trendingScore", "updated": "lastModified"}
    want = max(1, min(int(limit), 50))
    key = sorts.get(sort, "downloads")
    params = [("limit", str(min(100, want * 4) if originals else want)), ("sort", key), ("direction", "-1")]
    if query.strip():
        params.append(("search", " ".join(query.split())))
    if author.strip():
        params.append(("author", author.strip()))
    params += [("expand[]", k) for k in ("author", "safetensors", "config", "downloads", "likes", "gated", "createdAt",
                                          "lastModified", "pipeline_tag", "tags")]
    pool = KINDS.get(kind, SEARCH_TASKS)
    tasks = [task] if task in pool else list(pool)
    lists, errors = [], []
    for t in tasks:
        try:
            lists.append(_hub_models(params, t))
        except OSError as exc:
            errors.append((t, exc))
    if not lists:
        raise errors[0][1]
    if failed is not None:
        failed += [f"the Hub's {t} list ({exc})" for t, exc in errors]
    rows, seen = [], set()
    # each list comes back ranked; merge by the sort's own field where the rows carry it, else by rank
    ranked = [(i, r, m) for r, part in enumerate(lists) for i, m in enumerate(part or [])]
    if key in ("downloads", "likes") and all(key in m for _, _, m in ranked):
        ranked.sort(key=lambda x: (-(x[2].get(key) or 0), x[0]))
    elif key == "lastModified" and all(key in m for _, _, m in ranked):
        ranked.sort(key=lambda x: x[2].get(key) or "", reverse=True)
    else:
        ranked.sort(key=lambda x: (x[0], x[1]))
    found = []
    for _, _, m in ranked:
        mid = m.get("id") or m.get("modelId")
        if mid and mid not in seen:
            seen.add(mid)
            found.append({**m, "id": mid})
    for m in found:
        mid = m["id"]
        total = (m.get("safetensors") or {}).get("total")
        cfg = m.get("config") or {}
        archs = cfg.get("architectures") or []
        rows.append({"id": mid, "author": m.get("author"), "params_b": round(total / 1e9, 2) if total else None,
                     "architecture": archs[0] if archs else None, "model_type": cfg.get("model_type"),
                     "downloads": m.get("downloads"), "likes": m.get("likes"), "gated": bool(m.get("gated")),
                     "created": (m.get("createdAt") or "")[:10] or None,
                     "updated": (m.get("lastModified") or "")[:10] or None, "pipeline": m.get("pipeline_tag"),
                     **lineage(mid, m.get("tags") or [])})
    built = {(m["id"].split("/")[0].lower(), parent.lower()) for m in found
             for rel, parent in _parents(m.get("tags") or []) if rel == "finetune"}
    if not originals:
        _trace(rows[:want], built)
        return rows[:want]
    # the releases first, then the repos nothing records (labelled unknown); twice the rows asked are traced, so the
    # mirrors and finetunes found among them make room
    page = ([r for r in rows if r["kind"] == "original"] + [r for r in rows if r["kind"] == "unknown"])[:want * 2]
    _trace(page, built)
    kept = [r for r in page if r["kind"] in ("original", "unknown")]
    return sorted(kept, key=lambda r: r["kind"] != "original")[:want]


_PLAIN_TAGS = re.compile(r"^(transformers|safetensors|pytorch|gguf|endpoints_compatible|autotrain_compatible|"
                         r"text-generation-inference|region:.*|license:.*|[a-z]{2}|arxiv:.*|dataset:.*|base_model:.*)$")


def search_cards(query: str, limit: int = 10) -> list[dict[str, Any]]:
    """Models whose card text matches ``query``: the Hub's full-text search, which finds a model by what its card
    says ("invoice tagger", "one forward pass") where ``search`` matches only words in the repo id. Each row: id,
    what it is (its descriptive tags), what it is built on (``base_model``) and trained on (``datasets``), likes,
    when it changed, and the card's matching lines. ``OSError`` when the Hub cannot be reached."""
    if not query.strip():
        return []
    q = {"q": " ".join(query.split()), "type": "model", "limit": max(1, min(int(limit), 50))}
    url = f"{HF}/api/search/full-text?{urllib.parse.urlencode(q)}"
    try:
        d = _fetch(url) or {}
    except urllib.error.HTTPError as exc:
        raise OSError(f"Hugging Face answered HTTP {exc.code}") from None
    out = []
    for h in d.get("hits") or []:
        mid = h.get("name") or f"{h.get('repoOwner')}/{h.get('repoName')}"
        tags = [t.strip() for t in str(h.get("tags") or "").split(",") if t.strip()]
        text = "".join(x.get("text", "") for x in ((h.get("formatted") or {}).get("fileContent") or []))
        updated = h.get("updatedAt")
        out.append({"id": mid, "url": f"{HF}/{mid}",
                    "tags": [t for t in tags if not _PLAIN_TAGS.match(t)][:12],
                    "base_model": sorted({t.split(":")[-1] for t in tags if t.startswith("base_model:")}) or None,
                    "datasets": [t[8:] for t in tags if t.startswith("dataset:")][:5] or None,
                    "likes": h.get("likes"),
                    "updated": datetime.datetime.fromtimestamp(updated / 1000, datetime.UTC).date().isoformat()
                    if isinstance(updated, (int, float)) else None,
                    "card": re.sub(r"\s+", " ", text).strip()[:300] or None})
    return out


SAMPLING_KEYS = ("temperature", "top_p", "top_k", "min_p", "repetition_penalty")
ASSUMED_SAMPLING = {"temperature": 0.6, "top_p": 0.95}
"""Sampling for a model whose generation_config.json could not be read: what thinking models' cards advise (Qwen3,
DeepSeek-R1), said as assumed wherever it is used."""
EVAL_SEED = 0
"""The seed every sampled eval answer is drawn with, so a rerun draws the same answers."""


def generation_sampling(model_id: str) -> tuple[dict[str, Any], str]:
    """The model's own sampling settings (its generation_config.json on the Hub: temperature, top_p, top_k, min_p,
    repetition_penalty), cached under the OpenTrain home, and where they came from. Unreadable: ``ASSUMED_SAMPLING``,
    and said so."""
    base = model_id.split(":")[0].strip().strip("/")
    path = _cache(base, "generation")
    try:
        got = json.loads(path.read_text())
    except (OSError, ValueError):
        try:
            cfg = _fetch(f"{HF}/{urllib.parse.quote(base, safe='/')}/resolve/main/generation_config.json")
        except (urllib.error.HTTPError, OSError, ValueError):
            cfg = None
        got = None if not isinstance(cfg, dict) else {k: cfg[k] for k in SAMPLING_KEYS
                                                       if isinstance(cfg.get(k), (int, float))}
        if got is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(got))
    if got and got.get("temperature"):
        return got, f"{base}'s generation_config.json"
    return dict(ASSUMED_SAMPLING), f"assumed: no sampling settings read from {base}'s generation_config.json"


def sampling_for(model_id: str | None, decoding: Any) -> dict[str, Any]:
    """How an eval decodes (``inference.decoding``): ``{"params": request fields, "basis": why}``. Greedy (the default,
    and every model OpenTrain does not serve: the provider decodes its own way) is temperature 0. ``sampled``: the
    model's own sampling settings (``generation_sampling``) with ``EVAL_SEED``. A dict: those settings, as given."""
    if not model_id:
        return {"params": {"temperature": 0}, "basis": "greedy, or the provider's own decoding where it sets one"}
    if isinstance(decoding, dict):
        return {"params": {"seed": EVAL_SEED, **decoding}, "basis": "the dataset's inference.decoding"}
    if decoding != "sampled":
        return {"params": {"temperature": 0}, "basis": "greedy"}
    params, basis = generation_sampling(model_id)
    return {"params": {**params, "seed": EVAL_SEED}, "basis": basis}


_NO_HUB = contextvars.ContextVar("opentrain_no_hub", default=False)


@contextlib.contextmanager
def no_hub():
    """Within it, ``hub_facts`` answers from the catalog and the cache only: for code that must not leave the
    machine (a search listing many models, sizing a hypothetical model)."""
    token = _NO_HUB.set(True)
    try:
        yield
    finally:
        _NO_HUB.reset(token)


_HUB_MISS: dict[str, tuple[float, str]] = {}
"""Models the Hub could not answer for in this process, with when and why: asked again after ``HUB_RETRY_S``."""
HUB_RETRY_S = 600


def hub_facts(model_id: str) -> tuple[dict[str, Any], str | None]:
    """What the Hub says about a model (``resolve``: read once, then cached) and, when it says nothing, why not
    (``({}, reason)``: the Hub has no such model, or cannot be reached). Catalog models too: the Hub's safetensors
    and config are the model's own figures, the catalog's a rounded record. A model the Hub could not answer for is
    not asked again for ``HUB_RETRY_S``."""
    import time

    base = model_id.split(":")[0].strip().strip("/")
    seen = cached(base)
    if seen and (seen.get("weights_gb") or seen.get("params_b")):
        return seen, None
    if _NO_HUB.get():
        return seen or {}, "not looked up"
    miss = _HUB_MISS.get(base)
    if miss and time.time() - miss[0] < HUB_RETRY_S:
        return seen or {}, miss[1]
    try:  # a record with no size (read before weight files were counted) is read again
        return resolve(base, refresh=seen is not None), None
    except ModelNotFound as exc:
        why = str(exc)
    except (OSError, ValueError) as exc:
        why = f"could not ask Hugging Face ({exc})"
    _HUB_MISS[base] = (time.time(), why)
    return seen or {}, why


def cached(model_id: str) -> dict[str, Any] | None:
    """What ``resolve`` read about a model before, without asking the Hub."""
    try:
        return json.loads(_cache(model_id.split(":")[0]).read_text())
    except (OSError, ValueError):
        return None


def active_b(model_id: str) -> float | None:
    """Billions of parameters each token goes through (what the compute costs): a mixture of experts' active
    count (the catalog's, or ``30B-A3B`` -> 3 from the name), else ``size_b``."""
    base = model_id.split(":")[0]
    if base in BY_ID:
        return BY_ID[base].active_b
    m = re.search(r"[-_]A(\d+(?:\.\d+)?)[bB](?![a-zA-Z])", base.split("/")[-1])
    return float(m.group(1)) if m else size_b(model_id)


def size_b(model_id: str) -> float | None:
    """Billions of parameters (all of them: what has to fit in memory): the catalog's figure, else what the Hub
    said (``resolve``, cached), else read from the name (``Qwen3-8B`` -> 8, ``30B-A3B`` -> 30). None if unknown."""
    base = model_id.split(":")[0]
    if base in BY_ID:
        return BY_ID[base].total_b
    if (seen := cached(base)) and seen.get("params_b"):
        return float(seen["params_b"])
    m = re.search(r"(\d+(?:\.\d+)?)\s*[bB](?![a-zA-Z])", base.split("/")[-1])
    return float(m.group(1)) if m else None
