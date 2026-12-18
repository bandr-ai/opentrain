"""Model facts come from what the Hub says about the model (``models.resolve``, cached), not from its name: the
context a server allows, its parsers and thinking switch, the GPUs that hold it, whether the built-in loops can
train it. A model nothing was read about gets a labelled assumption, never a refusal."""

from __future__ import annotations

import json

from opentrain.recipes import models


def _hub(model_id: str, **facts):
    """What the Hub said about a model, as ``models.resolve`` caches it (tests never reach the Hub)."""
    p = models._cache(model_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"id": model_id, **facts}))


def test_the_server_context_is_the_models_own_when_shorter():
    _hub("acme/llama2-ish-7b", params_b=6.7, context=4096)
    _hub("acme/long-8b", params_b=8.0, context=131072)
    assert models.serve_context("acme/llama2-ish-7b") == 4096
    assert models.serve_context("acme/long-8b") == models.SERVE_CONTEXT
    assert models.serve_context("acme/never-read-3b") == models.SERVE_CONTEXT  # nothing read: the default
    assert models.serve_context("Qwen/Qwen3.5-4B") == models.get("Qwen/Qwen3.5-4B").context  # the catalog's
    cmd = models.serve_command("acme/llama2-ish-7b")
    assert cmd[cmd.index("--max-model-len") + 1] == "4096"
