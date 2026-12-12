from types import SimpleNamespace

import pytest

from opentrain.recipes.backends.harbor_rl import advantages
from opentrain.recipes.backends.modal_backend import sft_row
from opentrain.recipes.backends.modal_rl import rows_for


def test_one_turn_failure_keeps_negative_weight():
    messages = [{"role": "user", "content": "fix"}, {"role": "assistant", "content": "done"}]
    attempts = [SimpleNamespace(task_id="x", messages=messages, passed=v, error=None)
                for v in (True, False, False, False, None)]
    scored, counts = advantages(attempts)
    assert counts["masked"] == 1
    assert [sft_row(row)["advantage"] for row in rows_for(scored)] == [.75, -.25, -.25, -.25]
    attempts[1].messages = messages[:1]
    with pytest.raises(ValueError, match="missing transcript"):
        rows_for(scored)


def test_dedicated_server_requires_own_state(monkeypatch, tmp_path):
    from opentrain.recipes.backends.modal_backend import app_name

    monkeypatch.delenv("OPENTRAIN_MICRO_SERVE", raising=False)
    assert app_name("Qwen/Qwen3.5-4B") == "opentrain-serve-qwen-qwen3-5-4b"
    monkeypatch.setenv("OPENTRAIN_MICRO_SERVE", "1")
    monkeypatch.delenv("OPENTRAIN_MODAL_STATE", raising=False)
    with pytest.raises(ValueError):
        app_name("Qwen/Qwen3.5-4B")
    monkeypatch.setenv("OPENTRAIN_MODAL_STATE", str(tmp_path / "deployments.json"))
    assert app_name("Qwen/Qwen3.5-4B") == "ot-micro-serve-qwen-qwen3-5-4b"


def test_verified_timeout_is_a_negative_reward_but_missing_verdict_is_masked():
    attempts = [SimpleNamespace(task_id="x", passed=v, error=err, end_reason=end)
                for v, err, end in [(True, None, "finished"), (False, "expired", "timed_out"),
                                    (None, "expired", "timed_out"), (False, "build failed", "environment")]]
    scored, counts = advantages(attempts)
    assert counts["masked"] == 2
    assert [adv for _, adv in scored] == [0.5, -0.5]
