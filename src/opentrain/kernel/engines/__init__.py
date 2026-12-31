"""Model providers for the engine, and the catalogue of models it can pick from.

A model is named ``provider/model`` (``anthropic/claude-opus-5-6``, ``openrouter/qwen/qwen3-coder``,
``claude-code/opus``). Three kinds of provider:

- ``anthropic``: the Messages API through the official SDK (``pip install opentrain-cli[anthropic]``).
- OpenAI-compatible: ``openai``, ``openrouter``, ``together``, ``groq``, ``ollama``, ``lmstudio``,
  ``vllm`` and any ``providers`` entry in ``opentrain.jsonc`` with a ``base_url``.
- Agent providers: ``claude-code``, ``codex`` and ``cursor``. They run the user's own CLI under their
  own login; that CLI runs its own loop and calls OpenTrain's tools back through the MCP bridge,
  so permissions, spend and the event log apply exactly as with a direct provider.

Credentials come from the auth store (``opentrain`` ``/connect``) first, then the environment.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

from opentrain.kernel.llm import Model, parse_ref

# provider id -> (display name, env var for the key, base url or None, kind)
OPENAI_COMPATIBLE: dict[str, tuple[str, str | None, str]] = {
    "openai": ("OpenAI", "OPENAI_API_KEY", "https://api.openai.com/v1"),
    "openrouter": ("OpenRouter", "OPENROUTER_API_KEY", "https://openrouter.ai/api/v1"),
    "together": ("Together", "TOGETHER_API_KEY", "https://api.together.xyz/v1"),
    "groq": ("Groq", "GROQ_API_KEY", "https://api.groq.com/openai/v1"),
    "fireworks": ("Fireworks", "FIREWORKS_API_KEY", "https://api.fireworks.ai/inference/v1"),
    "ollama": ("Ollama (local)", None, "http://127.0.0.1:11434/v1"),
    "lmstudio": ("LM Studio (local)", None, "http://127.0.0.1:1234/v1"),
    "vllm": ("vLLM (local)", None, "http://127.0.0.1:8000/v1"),
}

# A small built-in catalogue; providers that list models (OpenAI-compatible /v1/models) add more.
CATALOGUE: list[Model] = [
    # Cache reads and 5-minute cache writes are priced per model (Anthropic pricing, 2026-12): reads are not
    # a tenth of input on every model.
    Model("anthropic", "claude-opus-5-6", "Claude Opus 5.6", 1_000_000, 128_000, 4.0, 20.0, True, 0.20, 5.0),
    Model("anthropic", "claude-opus-5-5", "Claude Opus 5.5", 1_000_000, 128_000, 4.0, 20.0, True, 0.20, 5.0),
    Model("anthropic", "claude-sonnet-5-6", "Claude Sonnet 5.6", 1_000_000, 128_000, 2.0, 10.0, True, 0.10, 2.50),
    Model("anthropic", "claude-sonnet-5-5", "Claude Sonnet 5.5", 1_000_000, 128_000, 2.0, 10.0, True, 0.10, 2.50),
    Model("anthropic", "claude-haiku-5-5", "Claude Haiku 5.5", 1_000_000, 128_000, 0.10, 0.50, True, 0.01, 0.125),
    Model("anthropic", "claude-fable-5-2", "Claude Fable 5.2", 1_000_000, 128_000, 8.0, 40.0, True, 0.20, 10.0),
    Model("claude-code", "default", "Claude Code (your login, its default model)", 1_000_000, 128_000),
    # an alias runs whatever the installed Claude Code calls its latest; a full id stays on that version
    Model("claude-code", "opus", "Claude Code · Claude Opus, latest (your login)", 1_000_000, 128_000),
    Model("claude-code", "claude-opus-5-6", "Claude Code · Claude Opus 5.6 (your login)", 1_000_000, 128_000),
    Model("claude-code", "claude-opus-5-5", "Claude Code · Claude Opus 5.5 (your login)", 1_000_000, 128_000),
    Model("claude-code", "sonnet", "Claude Code · Claude Sonnet, latest (your login)", 1_000_000, 128_000),
    Model("claude-code", "claude-sonnet-5-6", "Claude Code · Claude Sonnet 5.6 (your login)", 1_000_000, 128_000),
    Model("claude-code", "claude-sonnet-5-5", "Claude Code · Claude Sonnet 5.5 (your login)", 1_000_000, 128_000),
    Model("claude-code", "haiku", "Claude Code · Claude Haiku, latest (your login)", 1_000_000, 128_000),
    Model("codex", "default", "Codex (your ChatGPT login, its default model)", 272_000, 128_000),
    Model("cursor", "default", "Cursor (your login, its default model)", 200_000, 64_000),
    Model("openai", "gpt-6.1", "GPT 6.1", 400_000, 128_000, 2.0, 10.0, True),
    Model("openrouter", "qwen/qwen3-coder", "Qwen3 Coder (OpenRouter)", 262_000, 32_000, 0.3, 1.2),
    # Fireworks serverless chat models that accept tool calls, so one API key can run the agent loop.
    # Ids are what the inference API expects. Prices are USD per million tokens (models.dev, 2026-12); cached
    # prompt tokens are billed at half the input price (Fireworks' default discount) and writes cost nothing extra.
    Model("fireworks", "accounts/fireworks/models/deepseek-v4p1-flash-1214", "DeepSeek V4.1 Flash 1214", 1_048_576, 32_000, 0.15, 0.60, True, 0.075, 0.0),
    Model("fireworks", "accounts/fireworks/models/deepseek-v4p1-flash", "DeepSeek V4.1 Flash", 1_048_576, 32_000, 0.30, 1.20, True, 0.15, 0.0),
    Model("fireworks", "accounts/fireworks/models/glm-5p3-flash", "GLM 5.3 Flash", 1_048_573, 32_000, 0.15, 0.50, True, 0.075, 0.0),
    Model("fireworks", "accounts/fireworks/models/minimax-m3", "MiniMax M3", 512_000, 32_000, 0.30, 1.20, True, 0.15, 0.0),
    Model("fireworks", "accounts/fireworks/models/glm-5p3", "GLM 5.3", 1_048_573, 32_000, 1.40, 4.40, True, 0.7, 0.0),
    Model("fireworks", "accounts/fireworks/models/kimi-k3p1-pro", "Kimi K3.1 Pro", 1_048_576, 32_000, 2.0, 10.0, True, 1.0, 0.0),
    Model("fireworks", "accounts/fireworks/models/kimi-k3", "Kimi K3", 1_048_576, 32_000, 3.0, 15.0, True, 1.5, 0.0),
]

# How hard a model can be asked to think. Claude takes these through the API (``output_config.effort``) and through
# Claude Code (``--effort``); an OpenAI-compatible model that reasons takes ``reasoning_effort``. Codex lists its
# own per model, and Cursor's are separate models already, so neither is set here.
CLAUDE_EFFORTS = ("low", "medium", "high", "xhigh", "max")
for _m in CATALOGUE:
    if _m.provider in ("anthropic", "claude-code"):
        _m.efforts = CLAUDE_EFFORTS
    elif _m.reasoning and _m.provider in OPENAI_COMPATIBLE:
        _m.efforts = ("low", "medium", "high")


def effort_for(session: dict[str, Any], ref: str) -> str:
    """The effort the person picked for this chat, when the chat's model takes it; "" leaves the provider's own."""
    picked = session.get("effort") or ""
    return picked if picked in model_info(ref).efforts else ""


REPLY_TOKENS = 32_000


def reply_tokens(model: Model, effort: str) -> int:
    """The most one reply may write. Thinking counts towards it, so at the two highest levels a reply may use all the
    model can write (128,000 for Claude): at 32,000 it could be cut before it says or does anything. Never more than
    the model's own limit, which an API refuses."""
    return model.output if effort in ("xhigh", "max") else min(model.output, REPLY_TOKENS)


# Cheap tool-calling model: the one a Fireworks key uses when nothing else is connected.
FIREWORKS_AGENT = "fireworks/accounts/fireworks/models/deepseek-v4p1-flash-1214"


@dataclass
class ProviderInfo:
    id: str
    name: str
    kind: str  # "anthropic" | "openai" | "agent"
    base_url: str | None = None
    env: str | None = None
    connected: bool = False
    how: str = ""  # where the credential came from
    models: list[Model] = field(default_factory=list)

    def public(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "kind": self.kind, "base_url": self.base_url, "env": self.env,
                "connected": self.connected, "how": self.how,
                "models": [{"id": m.id, "ref": m.ref, "name": m.name, "context": m.context,
                            "input_price": m.input_price, "output_price": m.output_price,
                            "efforts": list(m.efforts), "effort_default": m.effort_default} for m in self.models]}


def _credential(provider: str) -> tuple[str | None, str]:
    """(key, where it came from). The auth store wins over the environment."""
    from opentrain.kernel import credentials

    stored = credentials.get(provider)
    if stored and stored.get("key"):
        return stored["key"], "connected"
    env = {"anthropic": "ANTHROPIC_API_KEY", **{k: v[1] for k, v in OPENAI_COMPATIBLE.items()}}.get(provider)
    if env and os.environ.get(env):
        return os.environ[env], f"${env}"
    return None, ""


def custom_providers() -> dict[str, dict[str, Any]]:
    from opentrain.kernel import config

    return config.load_global().get("providers", {}) or {}


def _custom_model(provider: str, spec: str | dict[str, Any]) -> Model:
    """One model of a provider in ``opentrain.jsonc``: a bare id, or an object with the model's settings."""
    if isinstance(spec, str):
        return Model(provider, spec, spec)
    reasoning = bool(spec.get("reasoning", False))
    levels = spec.get("efforts")
    if levels is None:
        levels = ("low", "medium", "high") if reasoning else ()
    elif isinstance(levels, str):
        levels = (levels,)
    return Model(provider, spec["id"], spec.get("name") or spec["id"],
                 context=int(spec.get("context", 200_000)),
                 output=int(spec.get("output", 8192)),
                 input_price=float(spec.get("input_price", 0.0)),
                 output_price=float(spec.get("output_price", 0.0)),
                 reasoning=reasoning,
                 cache_read_price=None if spec.get("cache_read_price") is None else float(spec["cache_read_price"]),
                 cache_write_price=None if spec.get("cache_write_price") is None else float(spec["cache_write_price"]),
                 efforts=tuple(x for x in levels if isinstance(x, str)),
                 effort_default=str(spec.get("effort_default") or ""))


def _custom_models(provider: str, spec: dict[str, Any]) -> list[Model]:
    return [_custom_model(provider, m) for m in spec.get("models", [])]


def providers() -> list[ProviderInfo]:
    out: list[ProviderInfo] = []
    key, how = _credential("anthropic")
    out.append(ProviderInfo("anthropic", "Anthropic", "anthropic", env="ANTHROPIC_API_KEY", connected=bool(key),
                            how=how, models=[m for m in CATALOGUE if m.provider == "anthropic"]))
    from opentrain.kernel.engines.agents import AGENTS, models_for

    for spec in AGENTS.values():
        ok, how = spec.connected()
        out.append(ProviderInfo(spec.id, spec.name, "agent", connected=ok, how=how, models=models_for(spec)))
    for pid, (name, env, base) in OPENAI_COMPATIBLE.items():
        key, how = _credential(pid)
        local = env is None
        out.append(ProviderInfo(pid, name, "openai", base_url=base, env=env, connected=bool(key) or local,
                                how=how or ("local" if local else ""),
                                models=[m for m in CATALOGUE if m.provider == pid]))
    for pid, spec in custom_providers().items():
        key, how = _credential(pid)
        models = _custom_models(pid, spec)
        out.append(ProviderInfo(pid, spec.get("name", pid), "openai", base_url=spec.get("base_url"),
                                env=spec.get("env"), connected=bool(key or spec.get("env") and os.environ.get(spec["env"])
                                                                    or not spec.get("env")),
                                how=how or "opentrain.jsonc", models=models))
    return out


def model_info(ref: str) -> Model:
    provider, mid = parse_ref(ref)
    for m in CATALOGUE:
        if m.provider == provider and m.id == mid:
            return m
    for pid, spec in custom_providers().items():
        if pid == provider:
            for m in _custom_models(pid, spec):
                if m.id == mid:
                    return m
    from opentrain.kernel.engines.agents import cached_model

    return cached_model(provider, mid) or Model(provider, mid, mid)


def default_model() -> str:
    """The first model that can run here: a stored or env key, else the user's Claude Code login."""
    from opentrain.kernel import config

    chosen = config.load_global().get("model")
    if chosen:
        return chosen
    if _credential("anthropic")[0]:
        return "anthropic/claude-opus-5-6"
    from opentrain.kernel.engines.agents import AGENTS

    for spec in sorted(AGENTS.values(), key=lambda x: x.default_rank):
        if spec.missing() is None:
            return f"{spec.id}/default"
    for pid in ("openrouter", "openai", "together", "groq", "fireworks"):
        if _credential(pid)[0]:
            if pid == "fireworks":
                return FIREWORKS_AGENT
            return next((m.ref for m in CATALOGUE if m.provider == pid), f"{pid}/default")
    return "claude-code/default"


class ProviderMissing(RuntimeError):
    pass


NO_ENGINE = ("Nothing here can run the agent yet. Install Claude Code (https://claude.com/claude-code) and run "
             "`claude` once to sign in, or set ANTHROPIC_API_KEY, or connect another model in Settings > "
             "The agent's model. Then start OpenTrain again.")


def engine_check() -> tuple[str, str | None]:
    """The model the agent will run on, and what to do before a first chat can run (None: it can run).
    ``default_model`` falls back to Claude Code when nothing is set up; this says so plainly instead."""
    ref = default_model()
    provider = parse_ref(ref)[0]
    from opentrain.kernel.engines.agents import AGENTS

    if provider == "scripted":
        return ref, None
    if provider in AGENTS:
        why = AGENTS[provider].missing()
    else:
        try:
            get(ref)
            why = None
        except ProviderMissing as exc:
            why = str(exc)
        except Exception:  # noqa: BLE001 - a provider that is set up but cannot be built here says so on use
            why = None
    from opentrain.kernel import config

    if why and not config.load_global().get("model") and all(a.missing() for a in AGENTS.values()):
        why = NO_ENGINE  # nothing chosen and nothing found: say what to install, not one provider's detail
    return ref, why


def claude_signed_in() -> bool | None:
    """Whether Claude Code looks signed in on this machine (an API key, a token, or an account in its config);
    None when it cannot tell. Advice only: Claude Code itself is the judge."""
    import json
    from pathlib import Path

    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"):
        return True
    home = Path.home()
    if (home / ".claude" / ".credentials.json").exists():
        return True
    try:
        cfg = json.loads((home / ".claude.json").read_text())
    except (OSError, ValueError):
        return None
    return bool(cfg.get("oauthAccount") or cfg.get("primaryApiKey"))


def get(ref: str):
    """A provider instance for ``ref``. Raises ProviderMissing with what to do about it."""
    provider, mid = parse_ref(ref)
    if provider == "scripted":
        from opentrain.kernel.engines.scripted import ScriptedProvider

        return ScriptedProvider.named(mid)
    from opentrain.kernel.engines.agents import AGENTS

    if provider in AGENTS:
        if (why := AGENTS[provider].missing()) is not None:
            raise ProviderMissing(why)
        return AGENTS[provider].make(mid)
    if provider == "anthropic":
        key, _ = _credential("anthropic")
        if not key:
            raise ProviderMissing("no Anthropic key: connect Anthropic in Settings, or set ANTHROPIC_API_KEY")
        from opentrain.kernel.engines.anthropic import AnthropicProvider

        return AnthropicProvider(key)
    spec = custom_providers().get(provider)
    if provider in OPENAI_COMPATIBLE or spec:
        name, env, base = OPENAI_COMPATIBLE.get(provider, (provider, None, None))
        base = (spec or {}).get("base_url") or base
        key, _ = _credential(provider)
        if not key and spec and spec.get("env"):
            key = os.environ.get(spec["env"])
        if not key and env:
            raise ProviderMissing(f"no {name} key: connect {name} in Settings, or set {env}")
        from opentrain.kernel.engines.openai_compat import OpenAICompatProvider

        return OpenAICompatProvider(provider, base, key, headers=(spec or {}).get("headers"))
    raise ProviderMissing(f"unknown provider {provider!r}: use one of {', '.join(['anthropic', *AGENTS, *OPENAI_COMPATIBLE])}, "
                           "or add it under `providers` in opentrain.jsonc")
