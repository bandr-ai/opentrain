"""Who attempts tasks: the provider line a base model is reached through."""

from __future__ import annotations

import pytest

from opentrain.evals import runners


def test_provider_parsing():
    assert runners.parse_provider("https://openrouter.ai/api/v1 key OPENROUTER_API_KEY") == \
        ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY")
    assert runners.parse_provider("http://localhost:11434/v1/") == ("http://localhost:11434/v1", None)
    with pytest.raises(ValueError):
        runners.parse_provider("sk-live-123")
