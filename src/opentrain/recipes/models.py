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


def thinks(model_id: str) -> bool:
    """Whether the model's chat template has a thinking switch that changes what it renders (hybrid models:
    Qwen3, Qwen3.5+, Gemma 4, Inkling). Instruct-only releases (Qwen3-*-Instruct-2507) and models without a
    reasoning parser do not think: for them the thinking setting is a no-op."""
    _, reason = family_of(model_id)
    return bool(reason) and "instruct" not in model_id.lower()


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
    """Chat-request fields for this model on vLLM (``chat_template_kwargs``). Reasoning models run with
    thinking off unless asked: a version is served with the thinking setting it was trained and scored with
    (``version_thinking``); the coding student is trained on transcripts without a thinking block."""
    kw = chat_template_kwargs(model_id, thinking)
    return {"chat_template_kwargs": kw} if kw else {}


def version_thinking(version: Any) -> bool | None:
    """The thinking setting a version was trained and scored with (``serving["thinking"]``, recorded when its
    training job ended), as ``thinking_for`` gives it. Versions from before it was recorded: off."""
    s = getattr(version, "serving", None) or {}
    return thinking_for(getattr(version, "base_model", "") or "", s.get("thinking"))


def serve_context(model_id: str) -> int:
    m = BY_ID.get(model_id)
    return m.context if m else 32768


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
                  served_name: str = "base", runtime_adapters: bool = False) -> list[str]:
    """The ``vllm serve`` command every self-hosted server runs (Modal, RunPod, this machine), so a model is
    served the same way wherever it runs: its tool-call and reasoning parsers with thinking off by default
    (``vllm_tool_args``), its context, vLLM's generation defaults rather than the model's, and each adapter
    ``{name: (path, rank)}`` under its name, ``--max-lora-rank`` rounded up to a size vLLM accepts. The API
    key is not part of it: each place adds ``--api-key`` from its own secret.

    ``runtime_adapters``: no adapter is named at start; the server loads any adapter by name on its first request
    (vLLM's filesystem resolver, set up by ``opentrain_modal._runtime_adapter_env``), so a newly trained model never needs a new server."""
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



# ---------------------------------------------------------------------------- any model on the Hub

HF = "https://huggingface.co"


class ModelNotFound(ValueError):
    """The Hub says there is no such model (or it is private or gated and no token can see it)."""


def _cache(model_id: str):
    from opentrain.kernel.home import home

    return home() / "cache" / "models" / (model_id.replace("/", "__") + ".json")


def _fetch(url: str, timeout: float = 15) -> Any:
    """GET JSON from the Hub, with the person's token when they connected one (gated models need it).
    ``urllib.error.HTTPError`` for an answer, ``OSError`` when the Hub cannot be reached."""
    headers = {"User-Agent": "opentrain"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as r:  # noqa: S310
        return json.loads(r.read().decode())


def resolve(model_id: str, *, refresh: bool = False) -> dict[str, Any]:
    """What the Hub says about a model: architecture, size (billions of parameters, from its safetensors), text or
    vision, context length, whether it has a chat template and whether that template thinks. Cached under the
    OpenTrain home after the first look. Raises ``ModelNotFound`` when the Hub has no such model, ``OSError``
    when it cannot be reached (and nothing is cached)."""
    model_id = model_id.split(":")[0].strip().strip("/")
    path = _cache(model_id)
    if path.is_file() and not refresh:
        try:
            return json.loads(path.read_text())
        except ValueError:
            pass
    q = urllib.parse.quote(model_id, safe="/")
    try:
        info = _fetch(f"{HF}/api/models/{q}")
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403, 404):
            gated = "" if os.environ.get("HF_TOKEN") else " (if it is gated or private: /connect huggingface)"
            raise ModelNotFound(f"Hugging Face has no model {model_id!r}{gated}; check the id, "
                                "e.g. Qwen/Qwen3.5-4B") from None
        raise OSError(f"Hugging Face answered HTTP {exc.code}") from None
    try:
        config = _fetch(f"{HF}/{q}/resolve/main/config.json")
    except (urllib.error.HTTPError, OSError, ValueError):
        config = info.get("config") or {}
    text = config.get("text_config") or config
    tok = (info.get("config") or {}).get("tokenizer_config")
    template = (tok or {}).get("chat_template") or ""
    if isinstance(template, list):  # several named templates
        template = " ".join(str(t.get("template", "")) for t in template)
    total = (info.get("safetensors") or {}).get("total")
    archs = config.get("architectures") or (info.get("config") or {}).get("architectures") or []
    out = {"id": info.get("id") or model_id, "architecture": archs[0] if archs else None,
           "model_type": config.get("model_type"),
           "params_b": round(total / 1e9, 2) if total else None,
           "vision": bool(config.get("vision_config")) or info.get("pipeline_tag") == "image-text-to-text",
           "context": text.get("max_position_embeddings"), "chat_template": bool(template) if tok is not None else None,
           "thinking": ("enable_thinking" in template or "<think>" in template) if template else None,
           "gated": bool(info.get("gated")), "pipeline": info.get("pipeline_tag"),
           # what loading it needs: the transformers it was saved with, and its own code (``auto_map``)
           "transformers_version": config.get("transformers_version"), "custom_code": bool(config.get("auto_map"))}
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


def labs(rows: list[dict]) -> set[str]:
    """What the Hub itself shows releasing its own models, read from a search's rows so no list of labs is kept here:
    an org one of whose repos names another of its repos as its base (Qwen, from Qwen/Qwen3.5-9B of
    Qwen/Qwen3.5-9B-Base), and a repo id other repos name as their base (Qwen/Qwen3.5-9B-Base, from its fine-tunes)."""
    out: set[str] = set()
    for m in rows:
        org = m["id"].split("/")[0].lower()
        for _, parent in _parents(m.get("tags") or []):
            out.add(parent.lower())
            if parent.split("/")[0].lower() == org:
                out.add(org)
    return out


def lineage(model_id: str, tags: list[str], released: set[str] | frozenset[str] = frozenset()) -> dict[str, str]:
    """Where a model comes from, read from the Hub's ``base_model:<relation>:<id>`` tags and the repo itself.
    ``quantized``: tagged so, or a quantized format by name or library (GGUF, AWQ, GPTQ, NVFP4, EXL2, MLX...), tags or
    not; ``adapter`` or ``merge``: tagged so; ``finetune``: a parent of another org; ``original``: released by the lab
    that made it (a parent of its own org, as Qwen/Qwen3-8B is of Qwen/Qwen3-8B-Base; or no parent, from an org in
    ``released`` or named as a base there, see ``labs``); ``unknown``: no lineage tags, which says nothing about where
    it came from (``of``: the parent)."""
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
    if parents or org in released or model_id.lower() in released:
        return {"kind": "original"}
    return {"kind": "unknown"}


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
    from (``lineage``). Language models are listed under two Hub tasks (Qwen3.5's own releases are image-text-to-text,
    its GGUF copies text-generation), so both are asked unless ``task`` names one, and the lists are merged and
    ranked together. ``originals``: only models released by the lab that made them, the base models a post-training
    run starts from (their Base and Instruct releases); then repos of unknown lineage,
    labelled so. Off: community fine-tunes, quantized copies, adapters and merges too. ``sort``: downloads, likes,
    trending or updated. ``author``: one org (Qwen, meta-llama). Discovery only: whether a model trains here is
    ``support``'s answer. ``OSError`` when the Hub cannot be reached; when one of the Hub tasks fails and another
    answers, the rows of the one that answered, and ``failed`` (a list the caller passes) gets what failed."""
    sorts = {"downloads": "downloads", "likes": "likes", "trending": "trendingScore", "updated": "lastModified"}
    want = max(1, min(int(limit), 50))
    key = sorts.get(sort, "downloads")
    params = [("limit", str(min(100, want * 4) if originals else want)), ("sort", key), ("direction", "-1")]
    if query.strip():
        params.append(("search", " ".join(query.split())))
    if author.strip():
        params.append(("author", author.strip()))
    params += [("expand[]", k) for k in ("safetensors", "config", "downloads", "likes", "gated", "lastModified",
                                          "pipeline_tag", "tags")]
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
    released = labs(found)
    for m in found:
        mid = m["id"]
        total = (m.get("safetensors") or {}).get("total")
        cfg = m.get("config") or {}
        archs = cfg.get("architectures") or []
        rows.append({"id": mid, "params_b": round(total / 1e9, 2) if total else None,
                     "architecture": archs[0] if archs else None, "model_type": cfg.get("model_type"),
                     "downloads": m.get("downloads"), "likes": m.get("likes"), "gated": bool(m.get("gated")),
                     "updated": (m.get("lastModified") or "")[:10] or None, "pipeline": m.get("pipeline_tag"),
                     **lineage(mid, m.get("tags") or [], released)})
    if originals:
        # after the releases the Hub records, the repos it records nothing about (a lab's model too new for anyone
        # to have built on it, or anyone's upload), labelled unknown
        rows = [r for r in rows if r["kind"] == "original"] + [r for r in rows if r["kind"] == "unknown"]
    return rows[:want]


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
