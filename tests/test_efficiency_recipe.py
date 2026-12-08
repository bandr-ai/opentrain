"""The pieces a "same accuracy, fewer tokens" run needs: thinking kept, the shortest correct answers kept,
attention-only adapters, a grader that reads the answer after the reasoning, and a length penalty."""

from __future__ import annotations

import random

from opentrain.recipes.backends import gpu_train


def test_lora_targets_attention_or_everything():
    assert gpu_train.lora_targets({}) == "all-linear"
    assert gpu_train.lora_targets({"lora_target": "attention"}) == ["q_proj", "k_proj", "v_proj", "o_proj"]


def test_the_grader_reads_the_answer_after_the_reasoning():
    assert gpu_train.final_answer("<think>maybe 5, no 4</think>\n\n4") == "4"
    assert gpu_train.final_answer("4") == "4"


class FakePolicy:
    """Samples fixed answers (token lists whose length is the reasoning length) and records what it trains on."""

    def __init__(self, groups):
        self.groups, self.trained = groups, []

    def stop(self):
        return False

    def sample(self, prompts, k, temperature, max_new):
        return [self.groups[tuple(p)] for p in prompts]

    def decode(self, ids):
        return "<think>" + "x" * len(ids) + "</think>" + ("right" if ids and ids[-1] == 1 else "wrong")

    def set_lr(self, lr):
        pass

    def step(self, batch, advantages):
        self.trained += [c for _, c in batch]
        return 0.0


def _items():
    return [{"p": [7], "text": "q", "reference": "right"}]


def test_rejection_keeps_the_shortest_correct_answers_when_asked():
    long_right, short_right, wrong = [0] * 30 + [1], [0] * 3 + [1], [0] * 2 + [2]
    groups = {(7,): [long_right, wrong, short_right]}
    grade = lambda p, a, r: 1.0 if a == r else 0.0  # noqa: E731
    s = {**gpu_train.DEFAULTS["rejection"], "rounds": 1, "keep": 1, "prefer": "shortest"}
    pol = FakePolicy(groups)
    pol.spec = {"batch_size": 4, "learning_rate": 1e-4}
    out = gpu_train._rejection(pol, _items(), s, lambda e: None, grade, random.Random(0), 0.0)
    assert pol.trained == [short_right]
    assert out["rounds"][0]["correct_tokens_mean"] == (31 + 4) / 2

    pol = FakePolicy(groups)
    pol.spec = {"batch_size": 4, "learning_rate": 1e-4}
    gpu_train._rejection(pol, _items(), {**s, "prefer": None}, lambda e: None, grade, random.Random(0), 0.0)
    assert pol.trained == [long_right]  # without it, the first correct answer is kept


def test_rl_length_penalty_prefers_the_shorter_correct_answer():
    long_right, short_right = [0] * 30 + [1], [0] * 3 + [1]
    groups = {(7,): [long_right, short_right]}
    grade = lambda p, a, r: 1.0 if a == r else 0.0  # noqa: E731
    pol = FakePolicy(groups)
    pol.spec = {"learning_rate": 1e-4}
    seen = []
    pol.step = lambda seqs, advs: seen.extend(zip([c for _, c in seqs], advs)) or 0.0
    s = {**gpu_train.DEFAULTS["rl"], "steps": 1, "prompts_per_step": 1, "samples": 2, "max_new_tokens": 40,
         "length_penalty": 0.5}
    gpu_train._rl(pol, _items(), s, lambda e: None, grade, random.Random(0), 0.0)
    adv = dict((len(c), a) for c, a in seen)
    assert adv[4] > 0 > adv[31]  # both correct; the short one is pushed up, the long one down


def test_length_penalty_never_makes_a_correct_answer_score_below_zero():
    long_right = [0] * 39 + [1]
    pol = FakePolicy({(7,): [long_right, [0, 2]]})
    pol.spec = {"learning_rate": 1e-4}
    seen = []
    pol.step = lambda seqs, advs: seen.extend(advs) or 0.0
    s = {**gpu_train.DEFAULTS["rl"], "steps": 1, "prompts_per_step": 1, "samples": 2, "max_new_tokens": 40,
         "length_penalty": 5.0}
    gpu_train._rl(pol, _items(), s, lambda e: None, lambda p, a, r: 1.0 if a == r else 0.0, random.Random(0), 0.0)
    # clamped to 1: the long correct answer scores 0 like the wrong one, so there is nothing to push either
    # way. Unclamped it would score 1 - 5 = -4 and be pushed below a wrong answer.
    assert seen == []


def test_fireworks_refuses_settings_its_loop_does_not_apply():
    import pytest

    from opentrain.kernel.plugs import TrainSpec
    from opentrain.recipes.backends.fireworks import FireworksBackend

    with pytest.raises(ValueError, match="thinking"):
        FireworksBackend._check(
            TrainSpec(base_model="x", data=__import__("pathlib").Path("d"), extra={"thinking": True}))


def test_evals_answer_with_the_datasets_recorded_settings(tmp_path, monkeypatch):
    from opentrain.data.datasets import Datasets
    from opentrain.evals import datasets as evals
    from opentrain.kernel.complete import Completion

    seen = []

    def fake(target, messages, **kw):
        seen.append(kw)
        return Completion(text="4", seconds=0.1, cost=0.0, input_tokens=5, output_tokens=7, billing="api")

    monkeypatch.setattr(evals, "complete", fake)
    state = tmp_path / ".opentrain"
    ds = Datasets(state)
    ds.add("m", [{"prompt": f"{i}+{4 - i}", "completion": "4"} for i in range(4)], input_key="prompt",
           output_key="completion", heldout=1.0)
    ds.update_meta("m", grader={"type": "exact"}, inference={"thinking": True, "max_tokens": 4096})
    rec = evals.run(state, tmp_path, "m", "openai/x", split="heldout")
    assert all(k["thinking"] is True and k["max_tokens"] == 4096 for k in seen)
    assert rec["inference"] == {"thinking": True, "max_tokens": 4096}
