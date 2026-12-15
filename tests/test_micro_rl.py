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


def test_how_a_timeout_trains_is_a_setting_per_run_or_per_task():
    """fail (the default, as evals count it): a model that stalls to the cap is penalised. skip: left out and
    counted, for a cap tight for the task. Infrastructure errors are always left out."""
    from opentrain.recipes.backends.harbor_rl import masked_note, timeout_rule

    attempts = [SimpleNamespace(task_id="x", passed=v, error=err, end_reason=end)
                for v, err, end in [(True, None, "finished"), (False, "expired", "timed_out"),
                                    (None, "expired", "timed_out"), (False, "build failed", "environment"),
                                    (False, None, "finished"), (False, "too long", "out_of_tokens")]]
    scored, counts = advantages(attempts)  # default: a timeout is a fail
    assert counts["masked"] == 1 and counts["timed_out"] == 0
    assert [a.end_reason for a, _ in scored].count("timed_out") == 2
    skip, counts = advantages(attempts, timeouts="skip")
    assert counts["masked"] == 3 and counts["timed_out"] == 2
    assert [a.end_reason for a, _ in skip] == ["finished", "finished", "out_of_tokens"]  # its own failure counts
    assert [round(adv, 4) for _, adv in skip] == [0.6667, -0.3333, -0.3333]
    assert masked_note(counts) == "3 masked (2 ran out of time, 1 errored or went ungraded; not counted as fails)"
    per_task = {"x": "skip", "*": "fail"}
    assert timeout_rule(per_task, "x") == "skip" and timeout_rule(per_task, "y") == "fail"
    assert advantages(attempts, timeouts=per_task)[1]["timed_out"] == 2
    with pytest.raises(ValueError, match="fail or skip"):
        timeout_rule("ignore", "x")


def test_efficiency_only_rewards_passes_and_masks_unknown_lengths():
    attempts = [SimpleNamespace(task_id="x", passed=v, tokens_out=n, error=None)
                for v, n in [(True, 1024), (True, 16384), (True, 0), (False, 5)]]
    assert not advantages(attempts[:2])[0]
    scored, counts = advantages(attempts, efficiency=0.2)
    assert counts["masked"] == 1
    weights = [adv for _, adv in scored]
    assert sum(weights) == pytest.approx(0)
    assert weights[0] > weights[1] > 0 > weights[2]
    assert weights[0] - weights[2] == pytest.approx(0.975)
    assert weights[1] - weights[2] == pytest.approx(0.8)


def test_flat_round_prints_rewards_and_skips_training(monkeypatch, tmp_path):
    from opentrain.data.tasks import Store
    from opentrain.evals import sample
    from opentrain.recipes.backends import modal_backend, modal_rl

    monkeypatch.setattr(Store, "ids", lambda self: ["one"])
    monkeypatch.setattr(Store, "__contains__", lambda self, i: i == "one")
    monkeypatch.setattr(Store, "get", lambda self, i: i)
    monkeypatch.setattr(modal_backend, "endpoint", lambda *a, **kw: None)
    monkeypatch.setattr(modal_backend, "wait_ready", lambda ep: None)
    attempts = [SimpleNamespace(task_id="one", passed=True, error=None, tokens_out=4096) for _ in range(2)]
    monkeypatch.setattr(sample, "sample_harbor", lambda *a, **kw: attempts)
    log = []
    out = modal_rl.run(tmp_path, "Qwen/Qwen3.5-4B", log=log.append, efficiency=0.2, k=2)
    assert out["adapter"] is None
    assert out["steps"][0]["reward"] == 0.9
    assert out["steps"][0]["pass_rate"] == 1
    assert any("PASS" in line and "advantage +0.0000" in line for line in log)


def test_calibration_round_tries_every_task_then_draws_from_the_mixed_ones(monkeypatch, tmp_path):
    from opentrain.data.tasks import Store
    from opentrain.evals import sample
    from opentrain.recipes.backends import modal_backend, modal_rl

    ids = ["easy", "hard", "split", "split2"]
    monkeypatch.setattr(Store, "ids", lambda self: ids)
    monkeypatch.setattr(Store, "__contains__", lambda self, i: i in ids)
    monkeypatch.setattr(Store, "get", lambda self, i: i)
    monkeypatch.setattr(modal_backend, "endpoint", lambda *a, **kw: None)
    monkeypatch.setattr(modal_backend, "wait_ready", lambda ep: None)
    monkeypatch.setattr(modal_rl, "rows_for", lambda scored: [])  # no training: only the sampling is checked
    asked = []
    outcome = {"easy": [True, True], "hard": [False, False], "split": [True, False], "split2": [False, True]}

    def fake(tasks, *a, **kw):
        asked.append(sorted(tasks))
        return [SimpleNamespace(task_id=t, passed=v, error=None, tokens_out=10) for t in tasks for v in outcome[t]]

    monkeypatch.setattr(sample, "sample_harbor", fake)
    out = modal_rl.run(tmp_path, "Qwen/Qwen3.5-4B", log=lambda _: None, k=2, steps=3, per_step=1, calibrate=True)
    assert asked[0] == sorted(ids)
    assert all(set(b) <= {"split", "split2"} for b in asked[1:]) and len(asked) == 3
    assert len(out["steps"]) == 3


def test_cancel_stops_before_the_next_round(monkeypatch, tmp_path):
    from opentrain.data.tasks import Store
    from opentrain.recipes.backends import modal_backend, modal_rl

    monkeypatch.setattr(Store, "ids", lambda self: ["one"])
    monkeypatch.setattr(Store, "__contains__", lambda self, i: i == "one")
    monkeypatch.setattr(modal_backend, "endpoint", lambda *a, **kw: None)
    out = modal_rl.run(tmp_path, "Qwen/Qwen3.5-4B", log=lambda _: None, k=2, cancelled=lambda: True)
    assert out["steps"] == [] and out["adapter"] is None
