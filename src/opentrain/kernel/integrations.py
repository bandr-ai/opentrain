"""Plugs: what connects to OpenTrain, and ``/connect``.

Five kinds plug in. Each has one place to look things up and one way to add credentials:

- **model providers** power the engine (``core.providers``),
- **trainers** run fine-tuning jobs (``opentrain.recipes.backends``; third parties register more through
  the ``opentrain.trainers`` entry point group),
- **base models**, offered per trainer,
- **data sources**: where sessions come from,
- **serving**: where a trained version answers (``opentrain model serve``).

``/connect <id>`` stores a key in the auth store (0600) and exports it into the server's
environment, so trainer workers and evaluator processes started later inherit it. Keys are
never written into a project or sent to a client.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

from opentrain.kernel import credentials

# id -> (name, kind, env var, how to get a key)
INTEGRATIONS: dict[str, tuple[str, str, str, str]] = {
    "anthropic": ("Anthropic", "provider", "ANTHROPIC_API_KEY", "https://platform.claude.com/settings/keys"),
    "openai": ("OpenAI", "provider", "OPENAI_API_KEY", "https://platform.openai.com/api-keys"),
    "openrouter": ("OpenRouter", "provider", "OPENROUTER_API_KEY", "https://openrouter.ai/keys"),
    "together": ("Together", "provider", "TOGETHER_API_KEY", "https://api.together.ai/settings/api-keys"),
    "groq": ("Groq", "provider", "GROQ_API_KEY", "https://console.groq.com/keys"),
    "fireworks": ("Fireworks", "provider", "FIREWORKS_API_KEY", "https://fireworks.ai/account/api-keys"),
    "tinker": ("Tinker (Thinking Machines)", "trainer", "TINKER_API_KEY", "https://tinker-console.thinkingmachines.ai"),
    "river": ("River (River AI)", "trainer", "RIVER_API_KEY", "https://console.river.ai"),
    "modal": ("Modal (GPUs, your account)", "trainer", "MODAL_TOKEN_ID", "https://modal.com/settings/tokens"),
    "runpod": ("RunPod (GPU pods, your account)", "trainer", "RUNPOD_API_KEY", "https://console.runpod.io/user/settings"),
    "huggingface": ("Hugging Face", "trainer", "HF_TOKEN", "https://huggingface.co/settings/tokens"),
    "kaggle": ("Kaggle (datasets)", "data", "KAGGLE_KEY", "https://www.kaggle.com/settings"),
    "prime": ("Prime Intellect", "trainer", "PRIME_API_KEY", "https://app.primeintellect.ai"),
    "claude_subscription": ("Claude subscription token", "provider", "CLAUDE_CODE_OAUTH_TOKEN", ""),
}

HINTS = {"claude_subscription": "Run `claude setup-token` in a terminal and paste the token it prints."}
"""How to get a credential that no web page hands out, shown with the secure field."""
NOT_EXPORTED = {"claude_subscription"}
"""Stored but never put in this process's environment: the Claude subscription token goes only to the Harbor run
of the Claude Code teacher, so the agent, workers and Claude Code chats started from here never see it."""

# Suggested open models for rented GPUs (Modal, RunPod): text models vLLM serves with LoRA. Suggestions, not the
# limit: any Hugging Face id works there, read from the Hub when it is set (``recipes.models.resolve``).
# "opd" names the same-family teacher on-policy distillation uses (recipes.TEACHERS).
GPU_MODELS: list[dict[str, Any]] = [
    {"id": "Qwen/Qwen2.5-0.5B-Instruct", "params": "0.5B", "note": "tiny: cheapest to train and serve; opd teacher "
                                                                     "Qwen2.5-7B"},
    {"id": "Qwen/Qwen2.5-1.5B-Instruct", "params": "1.5B", "note": "opd teacher Qwen2.5-7B"},
    {"id": "Qwen/Qwen3-1.7B", "params": "1.7B", "note": "served without thinking; opd teacher Qwen3-8B"},
    {"id": "Qwen/Qwen3-4B-Instruct-2507", "params": "4B", "note": "default: strong for its size, no thinking"},
    {"id": "Qwen/Qwen3-8B", "params": "8B", "note": "served without thinking"},
    {"id": "Qwen/Qwen3.5-2B", "params": "2B", "note": "newest Qwen; opd teacher Qwen3.5-9B"},
    {"id": "Qwen/Qwen3.5-4B", "params": "4B", "note": "opd teacher Qwen3.5-9B"},
    {"id": "Qwen/Qwen3.5-9B", "params": "9B", "note": ""},
    {"id": "Qwen/Qwen3.5-27B", "params": "27B", "note": "H200 to train"},
    {"id": "google/gemma-3-1b-it", "params": "1B", "note": "gated: connect Hugging Face; opd teacher gemma-3-4b"},
    {"id": "meta-llama/Llama-3.2-3B-Instruct", "params": "3B", "note": "gated: connect Hugging Face"},
    {"id": "meta-llama/Llama-3.1-8B-Instruct", "params": "8B", "note": "gated: connect Hugging Face"},
    {"id": "Qwen/Qwen3-14B", "params": "14B", "note": "H100 to train"},
]

# Base models each trainer can fine-tune (LoRA). Tinker's list follows its documentation.
from opentrain.recipes.models import CATALOG as _CAT  # noqa: E402


def _from_catalog(trainer: str) -> list[dict[str, Any]]:
    """Students for coding work first (``opentrain.recipes.models``), each with what it needs."""
    from opentrain.recipes.models import CATALOG

    return [{"id": m.id, "params": m.params(), "note": m.notes, "tier": m.tier, "coding": m.coding}
            for m in CATALOG if trainer in m.trainers]


from opentrain.recipes.backends.fireworks import MODELS as _FIREWORKS  # noqa: E402
from opentrain.recipes.backends.river import PRICES as _RIVER  # noqa: E402
from opentrain.recipes.backends.river import PRICES_AS_OF as _RIVER_AS_OF  # noqa: E402

BASE_MODELS: dict[str, list[dict[str, Any]]] = {
    "tinker": [
        *_from_catalog("tinker"),
        {"id": "Qwen/Qwen3-8B", "params": "8B", "note": "fast to train and to serve"},
        {"id": "Qwen/Qwen3-32B", "params": "32B", "note": "stronger, slower"},
        {"id": "Qwen/Qwen3-30B-A3B", "params": "30B MoE (3B active)", "note": "fast inference"},
        {"id": "Qwen/Qwen3-235B-A22B-Instruct-2507", "params": "235B MoE", "note": "largest"},
        {"id": "meta-llama/Llama-3.1-8B-Instruct", "params": "8B", "note": ""},
        {"id": "meta-llama/Llama-3.3-70B-Instruct", "params": "70B", "note": ""},
        {"id": "openai/gpt-oss-20b", "params": "20B MoE", "note": ""},
    ],
    "river": [{"id": m, "params": "", "note": f"${t}/M train tokens (River, {_RIVER_AS_OF})"}
              for m, (t, _, _) in _RIVER.items()],
    "modal": [*_from_catalog("modal"), *[m for m in GPU_MODELS if m["id"] not in {c.id for c in _CAT}]],
    "runpod": [*_from_catalog("runpod"), *[m for m in GPU_MODELS if m["id"] not in {c.id for c in _CAT}]],
    "colab": [*_from_catalog("runpod"), *[m for m in GPU_MODELS if m["id"] not in {c.id for c in _CAT}]],
    "fireworks": [{"id": m.tokenizer, "params": m.size,
                   "note": f"serverless LoRA ({fid})" + (", free tier" if m.free else "")}
                  for fid, m in _FIREWORKS.items()],
    "local": [
        {"id": "Qwen/Qwen3-0.6B", "params": "0.6B", "note": "runs on a laptop (MPS or CPU)"},
        {"id": "Qwen/Qwen3-1.7B", "params": "1.7B", "note": "laptop with 16GB+"},
        {"id": "Qwen/Qwen3-4B", "params": "4B", "note": "a GPU with 24GB+"},
        {"id": "Qwen/Qwen3-8B", "params": "8B", "note": "a GPU with 40GB+"},
    ],
    "fake": [{"id": "fake/model", "params": "-", "note": "for tests and demos; trains nothing"}],
}


def _read(path: Path) -> str | None:
    try:
        return path.read_text().strip() or None
    except OSError:
        return None


def found_elsewhere(iid: str) -> tuple[str, str | None] | None:
    """A login another tool already keeps on this machine: (where it is, the key if OpenTrain must
    export it itself). Nothing to paste when the person has already signed in with that tool."""
    home = Path.home()
    if iid == "huggingface":
        hf_home = Path(os.environ.get("HF_HOME") or home / ".cache" / "huggingface")
        for p in (Path(os.environ["HF_TOKEN_PATH"]) if os.environ.get("HF_TOKEN_PATH") else None,
                  hf_home / "token", home / ".huggingface" / "token"):
            if p and (key := _read(p)):
                return f"{p} (huggingface-cli login)", key
    elif iid == "kaggle":
        cfg = Path(os.environ.get("KAGGLE_CONFIG_DIR") or home / ".kaggle")
        if (cfg / "kaggle.json").is_file() or (cfg / "access_token").is_file():
            return f"{cfg} (kaggle CLI)", None
    elif iid == "modal":
        p = Path(os.environ.get("MODAL_CONFIG_PATH") or home / ".modal.toml")
        if p.is_file() and "token_id" in (_read(p) or ""):
            return f"{p} (modal setup)", None
    elif iid == "runpod":
        for p in (home / ".runpod" / "config.toml", home / ".runpod.yaml"):
            if p.is_file() and "apikey" in (_read(p) or "").lower().replace("_", ""):
                return f"{p} (runpodctl)", None
    elif iid == "fireworks":
        p = home / ".fireworks" / "auth.ini"
        if p.is_file() and "api_key" in (_read(p) or ""):
            return f"{p} (firectl)", None
    return None


def load_into_env() -> list[str]:
    """Export stored keys, and logins other tools keep, into this process's environment (never
    overriding what is already set). Workers and Modal secrets started later inherit them."""
    done = []
    for iid, (_, _, var, _) in INTEGRATIONS.items():
        if os.environ.get(var) or iid in NOT_EXPORTED:
            continue
        stored = credentials.get(iid)
        if stored and stored.get("key"):
            _export(iid, stored["key"])
            done.append(iid)
        elif (found := found_elsewhere(iid)) and found[1]:
            os.environ[var] = found[1]
            done.append(iid)
    return done


def connect(iid: str, key: str) -> dict[str, Any]:
    if iid not in INTEGRATIONS:
        from opentrain.kernel.engines import custom_providers

        if iid not in custom_providers():
            raise KeyError(f"no integration {iid!r}; known: {', '.join(INTEGRATIONS)}")
        credentials.set_key(iid, key.strip())
        return status(iid)
    key = key.strip()
    if not key:
        raise ValueError("the key is empty")
    if iid == "modal" and not re.fullmatch(r"ak-\S+[:\s]+as-\S+", key):
        raise ValueError("paste the Modal token as token_id:token_secret (ak-...:as-...)")
    credentials.set_key(iid, key)
    _export(iid, key)
    return status(iid)


def _export(iid: str, key: str) -> None:
    if iid in NOT_EXPORTED:
        return
    if iid == "modal":  # one stored value, two variables
        tid, sec = re.split(r"[:\s]+", key, maxsplit=1)
        os.environ["MODAL_TOKEN_ID"], os.environ["MODAL_TOKEN_SECRET"] = tid, sec
    else:
        os.environ[INTEGRATIONS[iid][2]] = key


def disconnect(iid: str) -> bool:
    removed = credentials.remove(iid)
    if iid in INTEGRATIONS and removed:
        os.environ.pop(INTEGRATIONS[iid][2], None)
        if iid == "modal":
            os.environ.pop("MODAL_TOKEN_SECRET", None)
    return removed


def status(iid: str) -> dict[str, Any]:
    name, kind, var, url = INTEGRATIONS.get(iid, (iid, "provider", "", ""))
    stored = credentials.listing().get(iid)
    elsewhere = None if stored else found_elsewhere(iid)
    env = bool(var and os.environ.get(var))
    return {"id": iid, "name": name, "kind": kind, "env": var, "url": url,
            "connected": bool(stored) or env or bool(elsewhere),
            "via": ("connected" if stored else f"found at {elsewhere[0]}" if elsewhere
                    else f"${var}" if env else None),
            "hint": stored["hint"] if stored else None}


PURPOSE = {
    "claude-code": ("agent", "Runs the agent in your chats and solves training tasks, on your Claude plan."),
    "codex": ("agent", "The same, on your ChatGPT plan: pick a codex model in a chat."),
    "cursor": ("agent", "The same, on your Cursor plan: pick a cursor model in a chat."),
    "modal": ("compute", "GPUs on your Modal account: serves the model, trains it, scores it."),
    "runpod": ("compute", "GPU pods on your RunPod account, for the same runs."),
    "colab": ("compute", "GPUs on Google Colab, with the compute units of your Google AI or Colab plan: trains here, and "
              "the trained model lands on this machine."),
    "tinker": ("compute", "Managed training on Thinking Machines' service."),
    "river": ("compute", "Managed training and serving on River AI's service, Tinker-style."),
    "fireworks": ("compute", "One API key. Chats run on Fireworks models, and fine-tunes, coding traces included, run on its serverless trainer: free for some models."),
    "prime": ("compute", "GPUs on Prime Intellect."),
    "anthropic": ("models", "Claude by API key: the agent or a judge, billed per token."),
    "claude_subscription": ("models", "Claude Code as the task teacher on your Claude plan, no API charge "
                                      "(`claude setup-token` prints it)."),
    "openai": ("models", "OpenAI by API key, billed per token."),
    "openrouter": ("models", "Many hosted models through one key."),
    "together": ("models", "Hosted open models."),
    "groq": ("models", "Fast hosted open models."),
    "huggingface": ("data", "Download gated base models and datasets; publish a trained one."),
    "kaggle": ("data", "Import Kaggle datasets."),
}
"""What each connection is for, by group: agent, compute, models, data."""


def listing() -> list[dict[str, Any]]:
    from opentrain.kernel.engines.codex import codex_path, signed_in
    from opentrain.kernel.engines.cursor import cursor_path
    from opentrain.kernel.engines.cursor import signed_in as cursor_login

    out = [status(i) for i in INTEGRATIONS]
    claude = shutil.which("claude")
    codex, codex_login = codex_path(), signed_in()
    cursor, cursor_how = cursor_path(), cursor_login()
    out[:0] = [
        {"id": "claude-code", "name": "Claude Code", "kind": "provider", "env": None,
         "url": "https://claude.com/claude-code", "connected": bool(claude), "via": claude, "hint": None,
         "how": None if claude else "Install Claude Code, then run `claude` once in a terminal to sign in."},
        {"id": "codex", "name": "Codex", "kind": "provider", "env": None, "url": "https://developers.openai.com/codex",
         "connected": bool(codex and codex_login), "via": f"signed in with {codex_login}" if codex and codex_login
         else None, "hint": None,
         "how": None if codex and codex_login else "Install Codex, then run `codex login` in a terminal." if not codex
         else "Run `codex login` in a terminal to sign in."},
        {"id": "cursor", "name": "Cursor", "kind": "provider", "env": None, "url": "https://cursor.com/cli",
         "connected": bool(cursor and cursor_how), "via": f"signed in with {cursor_how}" if cursor and cursor_how
         else None, "hint": None,
         "how": None if cursor and cursor_how else "Install the Cursor CLI (curl https://cursor.com/install -fsS | bash), "
         "then run `cursor-agent login`." if not cursor else "Run `cursor-agent login` in a terminal to sign in."},
    ]
    from opentrain.recipes.backends.colab_backend import INSTALL, SIGN_IN, ColabBackend, cli

    ok, why = ColabBackend(Path(".")).available()
    out.append({"id": "colab", "name": "Google Colab (GPUs, your Google plan)", "kind": "trainer", "env": None,
                "url": "https://github.com/googlecolab/google-colab-cli", "connected": ok,
                "via": f"signed in with {cli()}" if ok else None, "hint": None,
                "how": None if ok else why if sys.platform == "win32" else
                f"Run `{INSTALL}`, then `{SIGN_IN}` in a terminal to sign in to Google." if not cli() else
                f"Run `{SIGN_IN}` in a terminal to sign in to Google."})
    for row in out:
        row["group"], row["what"] = PURPOSE.get(row["id"], ("models" if row["kind"] == "provider" else "compute", ""))
    return out


def trainers(state: Path) -> list[dict[str, Any]]:
    from opentrain.recipes.backends import list_backends

    needs = {"tinker": "tinker", "river": "river", "fireworks": "fireworks", "modal": "modal", "runpod": "runpod"}
    any_hf = "suggestions: any Hugging Face model id works here (trainer_set reads it from the Hub)"
    return [{"name": n, "available": ok, "detail": why, "credential": needs.get(n),
             "base_models": BASE_MODELS.get(n, []), **({"base_models_note": any_hf} if n in ("modal", "runpod", "colab") else {})}
            for n, ok, why in list_backends(state)]


def data_sources() -> list[dict[str, Any]]:
    """Every coding agent whose logs OpenTrain reads (``traces_import``, ``tasks_mine``), and how many it found."""
    from opentrain.data.traces.readers import scan

    return [{"id": s["name"], "name": f"{s['label']} sessions", "path": (s["roots"] or [""])[0],
             "found": s["count"], "supported": True} for s in scan()]


def load_plugins() -> list[str]:
    """Register trainer backends published by other packages (entry point group ``opentrain.trainers``)."""
    from importlib.metadata import entry_points

    from opentrain.recipes.backends import BACKENDS

    added = []
    for ep in entry_points(group="opentrain.trainers"):
        if ep.name not in BACKENDS:
            BACKENDS[ep.name] = ep.load()
            added.append(ep.name)
    return added
