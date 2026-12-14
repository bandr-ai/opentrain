"""RL correctness without a GPU: cut-off samples, reproducible sampling seeds, per-transcript loss on Tinker, one
set of RL defaults, and the plan a python reward gets."""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest

from opentrain.recipes import defaults
from opentrain.recipes.backends import algorithm, gpu_train, harbor_rl, modal_rl


class Pol:
    """Samples fixed completions; ids ending in 9 ended on their own (the end-of-turn token)."""

    def __init__(self, group, finished=True):
        self.group, self.spec, self.seen = group, {"learning_rate": 1e-4}, []
        if finished:
            self.finished = lambda ids: bool(ids) and ids[-1] == 9

    def stop(self):
        return False

    def sample(self, prompts, k, temperature, max_new):
        return [self.group for _ in prompts]

    def decode(self, ids):
        return "<think>" + "x" * len(ids) + ("</think>right" if ids[-1] == 9 else " and right so far")

    def set_lr(self, lr):
        pass

    def step(self, seqs, advs):
        self.seen += list(zip([c for _, c in seqs], advs))
        return 0.0


def _rl(pol, max_new=4, samples=4):
    events = []
    s = {**algorithm.DEFAULTS["rl"], "steps": 1, "prompts_per_step": 1, "samples": samples, "max_new_tokens": max_new}
    grade = lambda p, a, r: 1.0 if "right" in a else 0.0  # noqa: E731 - a lenient check that a cut-off passes
    out = algorithm.rl(pol, [{"p": [1], "text": "q", "reference": "right"}], s, events.append, grade,
                       random.Random(0), 0.0)
    return out, [e for e in events if e["event"] == "step"]


def test_an_answer_cut_off_at_max_new_tokens_scores_zero_and_the_log_says_how_many():
    done, cut = [0, 9], [0, 0, 0, 0]  # finished within budget; used all 4 tokens without ending
    pol = Pol([done, cut, cut, done])
    out, steps = _rl(pol)
    assert [a for c, a in pol.seen if c == cut] == [-0.5, -0.5]  # scored 0, not passed by the lenient check
    assert steps[0]["cut_off"] == 0.5 and out["cut_off"] == 0.5 and steps[0]["reward"] == 0.5
    assert steps[0]["note"] == ("4 samples with signal; 50% of answers were cut off at max_new_tokens (4) before "
                                "they finished and scored 0: raise max_new_tokens")


def test_a_finished_answer_of_exactly_max_new_tokens_is_not_cut_off():
    pol = Pol([[0, 0, 0, 9], [0, 0, 0, 9]])
    _, steps = _rl(pol, samples=2)
    assert steps[0]["cut_off"] == 0 and "cut off" not in steps[0]["note"]
    assert not algorithm.cut_off(Pol([], finished=False), [0, 0, 9], 4)
    assert algorithm.cut_off(Pol([], finished=False), [0, 0, 0, 9], 4)  # a policy that cannot tell: budget used


def test_rejection_keeps_no_cut_off_answer_even_when_the_check_passes_it():
    pol = Pol([[0, 0, 0, 0], [0, 9]])
    pol.spec = {"batch_size": 4, "learning_rate": 1e-4}
    s = {**algorithm.DEFAULTS["rejection"], "rounds": 1, "samples": 2, "max_new_tokens": 4}
    events = []
    out = algorithm.rejection(pol, [{"p": [1], "text": "q", "reference": "right"}], s, events.append,
                              lambda p, a, r: 1.0 if "right" in a else 0.0, random.Random(0), 0.0)
    assert [c for c, _ in pol.seen] == [[0, 9]] and out["rounds"][0]["cut_off"] == 0.5
    assert any("cut off" in e.get("note", "") for e in events if e["event"] == "log")


def test_the_sampling_seed_follows_the_spec_seed_and_the_step():
    def seeds(seed, steps):
        p = SimpleNamespace(seed=seed, done=0, _sampled=0)
        out = []
        for d in range(steps):
            p.done = d
            out.append(gpu_train.Policy.sampling_seed(p))
        return out

    assert seeds(0, 3) == seeds(0, 3)  # the same spec samples the same answers again
    assert len(set(seeds(0, 3))) == 3 and seeds(1, 3) != seeds(0, 3)
    assert "random.randint" not in open(gpu_train.__file__).read()


def test_no_model_name_is_special_cased_in_the_rl_path():
    for mod in (gpu_train, algorithm, modal_rl, harbor_rl):
        src = open(mod.__file__).read()
        assert 'base_model"] ==' not in src and "base_model ==" not in src, mod.__name__
        assert '"Qwen/' not in src, mod.__name__


def test_tinker_loss_is_the_token_mean_over_the_update():
    rendered = [([1, 2, 3], [0.0, 1.0, 1.0], 1.0, "a"),
                ([1, 2, 3, 4, 5], [1.0, 1.0, 1.0, 1.0, 0.0], -1.0, "b"),
                ([1, 2, 3], [0.0, 1.0, 1.0], -1.0, "b")]
    w = harbor_rl.token_mean(rendered)  # 8 trained tokens: each weighs its advantage / 8, as on Modal
    assert w[0] == [0.0, 0.125, 0.125] and w[1] == [-0.125] * 4 + [0.0] and w[2] == [0.0, -0.125, -0.125]


def test_a_round_is_several_small_updates_that_warm_up():
    # each task's attempts stay in one update; by default one update per task
    groups = ["a", "a", "b", "b", "c", "c", "a"]
    assert algorithm.round_updates(groups) == [[0, 1, 6], [2, 3], [4, 5]]
    assert algorithm.round_updates(groups, 2) == [[0, 1, 4, 5, 6], [2, 3]]
    assert algorithm.round_updates(groups, 1) == [list(range(7))] and algorithm.round_updates(groups, 9) == \
        algorithm.round_updates(groups)
    # the first round warms up from a fraction of the rate; later rounds run at it
    first = algorithm.round_lrs(0, 3, 4, 4e-5)
    assert first == pytest.approx([1e-5, 2e-5, 3e-5, 4e-5]) and algorithm.round_lrs(1, 3, 2, 4e-5) == [4e-5] * 2
    assert algorithm.round_lrs(0, 1, 4, 4e-5) == pytest.approx([2e-5, 4e-5, 4e-5, 4e-5])  # a run of one round
    assert algorithm.round_lrs(0, 3, 2, 4e-5, warmup_rounds=2) == pytest.approx([1e-5, 2e-5])  # set by the person
    assert algorithm.round_lrs(1, 3, 2, 4e-5, warmup_rounds=2) == pytest.approx([3e-5, 4e-5])
    assert algorithm.round_lrs(0, 3, 2, 4e-5, warmup_rounds=0) == [4e-5] * 2


def test_rl_defaults_have_one_source():
    assert {m: algorithm.DEFAULTS[m] for m in defaults.SAMPLING} == defaults.SAMPLING
    assert gpu_train.DEFAULTS is algorithm.DEFAULTS
    assert modal_rl.DEFAULTS["learning_rate"] == defaults.RL_LEARNING_RATE == defaults.rl_learning_rate(4)
    assert defaults.rl_learning_rate(30) == defaults.RL_LEARNING_RATE / 2
    from opentrain.recipes.backends import agent_rl

    for k in ("rounds", "tasks_per_round", "attempts", "learning_rate", "lora_rank", "timeouts"):  # one recipe
        assert modal_rl.DEFAULTS[k] == harbor_rl.DEFAULTS[k] == agent_rl.DEFAULTS[k], k
    # the names each trainer used before still read as the recipe's
    old = harbor_rl.settings({"steps": 3, "prompts_per_step": 2, "samples": 5})
    assert (old["rounds"], old["tasks_per_round"], old["attempts"]) == (3, 2, 5)
    grader = {"type": "number"}
    r = defaults.recipe("reason", 400, "Qwen/Qwen3.5-4B", method="rl", grader=grader)
    assert r["learning_rate"] == defaults.RL_LEARNING_RATE and r["extra"]["steps"] == 50  # rows / 8
    assert defaults.recipe("reason", 40, "Qwen/Qwen3.5-4B", method="rl", grader=grader)["extra"]["steps"] == 20
    assert defaults.recipe("reason", 5000, "Qwen/Qwen3.5-4B", method="rl", grader=grader)["extra"]["steps"] == 100
    doc = open(__file__.rsplit("/tests/", 1)[0] + "/docs/RECIPES.md").read()
    assert "steps = rows / 8" in doc and "lr 4e-5" in doc


def test_a_python_reward_gets_rejection_and_rl_in_its_plan():
    python = {"type": "python", "source": "def reward(p, a, r):\n    return 1.0, ''\n"}
    kind = defaults.task_kind(python, ["a long free-form answer"] * 10)
    r = defaults.recipe(kind, 200, "some/unknown-model-4B", grader=python)
    assert "rejection" in r["plan"] and "rl" in r["plan"] and r["plan"][0] == "sft"
    assert defaults.recipe(kind, 200, "some/unknown-model-4B", method="rl", grader=python)["extra"]["grader"] == python
    judge = {"type": "judge"}
    assert defaults.recipe(defaults.task_kind(judge), 200, "some/unknown-model-4B", grader=judge)["plan"] == ["sft"]
