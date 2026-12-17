"""Going on from a save, without a GPU or torch: what ``gpu_train.run`` loads from where, where a resumed
sampling run picks its schedule back up, the policy copies vLLM reads, and an agent-RL batch with one
over-long attempt."""

from __future__ import annotations

import os
import random

import pytest

from opentrain.recipes.backends import algorithm, checkpoints, gpu_train


class FakePolicy:
    """What ``gpu_train.run`` asks of a policy, recorded."""

    made: list[FakePolicy] = []

    def __init__(self, spec, out_dir, log, tok=None):
        self.spec, self.out_dir, self.log = spec, out_dir, log
        self.s = gpu_train.settings(spec)
        self.done = self.rounds_done = 0
        self.opt_restored = False
        self.restored: list[tuple[str, str | None]] = []
        self.trained: list[list[dict]] = []
        self.saves = None
        self.finals: list[bool] = []
        FakePolicy.made.append(self)

    def sync(self):
        pass

    def restore(self, path, weights_from=None):
        self.restored.append((path, weights_from))
        meta = checkpoints.read_meta(path)
        self.done = int(meta.get("step") or 0)
        self.opt_restored = os.path.exists(os.path.join(path, "optimizer.pt"))
        return self.done

    def set_lr(self, lr):
        pass

    def masked_step(self, batch):
        self.trained.append(batch)
        self.done += 1
        return 0.0

    def checkpoint(self, final=False):
        self.finals.append(final)

    def save(self):
        pass


@pytest.fixture
def fake(monkeypatch):
    FakePolicy.made.clear()
    monkeypatch.setattr(gpu_train, "Policy", FakePolicy)
    monkeypatch.setattr(gpu_train, "load_tokenizer", lambda model: object())

    def tokens(tok, row, max_tokens, skipped=None):
        if row.get("too_long"):  # one turn longer than any window: left out and recorded
            if skipped is None:
                raise ValueError("a turn is longer than max_tokens")
            skipped.append({"why": "too long"})
            return []
        return [{"input_ids": [1, 2], "labels": [-100, 2]}]

    monkeypatch.setattr(gpu_train, "trace_tokens", tokens)
    return FakePolicy.made


def _attempt(group, adv, **kw):
    return {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"},
                         {"role": "user", "content": "go on"}, {"role": "assistant", "content": "b"}],
            "advantage": adv, "group": group, **kw}


SPEC = {"method": "sft", "base_model": "m", "lora_rank": 4, "learning_rate": 1e-4, "epochs": 1, "batch_size": 2,
        "max_tokens": 512, "extra": {}}


def _init(tmp_path, save: str, final: bool):
    """A finished parent job's folder: its adapter, and one save under ``checkpoints``."""
    init = tmp_path / "parent"
    (init / "checkpoints" / save).mkdir(parents=True)
    (init / "adapter_model.safetensors").write_text("final weights")
    (init / "checkpoints" / save / "optimizer.pt").write_text("adam")
    checkpoints.write_meta(str(init / "checkpoints" / save), 100, **({"final": True} if final else {}))
    return init


def test_a_start_from_an_sft_parent_takes_its_final_adapter_not_its_last_cadence_save(tmp_path, fake):
    # a TRL SFT parent saved checkpoint-100 of 120 on its cadence, then wrote its final adapter: the weights are
    # the final adapter's, and the cadence save's optimizer (for other weights) is not taken
    init = _init(tmp_path, "checkpoint-100", final=False)
    logs: list[str] = []
    gpu_train.run({**SPEC, "extra": {"init_dir": str(init)}}, [_attempt("a", 0.5), _attempt("a", -0.5)],
                  str(tmp_path / "out"), lambda e: logs.append(e.get("note", "")))
    pol = fake[0]
    assert pol.restored == [(str(init), None)]
    assert pol.finals == [True]  # this round's last save is marked final, for the next round
    assert any("optimizer starts fresh" in line for line in logs)


def test_a_start_from_the_last_agent_rl_round_takes_its_final_saves_optimizer(tmp_path, fake):
    init = _init(tmp_path, "step-100", final=True)
    logs: list[str] = []
    gpu_train.run({**SPEC, "extra": {"init_dir": str(init)}}, [_attempt("a", 0.5), _attempt("a", -0.5)],
                  str(tmp_path / "out"), lambda e: logs.append(e.get("note", "")))
    save = str(init / "checkpoints" / "step-100")
    assert fake[0].restored == [(save, str(init))]  # optimizer and step from the save, weights from the adapter
    assert any("with its optimizer state (step 100)" in line for line in logs)


def test_an_over_long_attempt_leaves_its_task_out_not_the_whole_update(tmp_path, fake):
    rows = [_attempt("a", 0.5), _attempt("a", -0.5), _attempt("b", 0.5, too_long=True), _attempt("b", -0.5)]
    logs: list[str] = []
    gpu_train.run(SPEC, rows, str(tmp_path / "out"), lambda e: logs.append(e.get("note", "")))
    trained = [ex for batch in fake[0].trained for ex in batch]
    assert trained and {ex["group"] for ex in trained} == {"a"}  # task b's other attempt is left out too
    assert any("left out 1 of 2 tasks" in line for line in logs)


def test_an_update_with_every_task_left_out_fails_before_training(tmp_path, fake):
    with pytest.raises(ValueError, match="no RL attempt is left"):
        gpu_train.run(SPEC, [_attempt("a", 0.5, too_long=True), _attempt("a", -0.5)], str(tmp_path / "out"),
                      lambda e: None)
    assert not fake  # no model was loaded


def test_a_resumed_sampling_run_gets_its_start_step(tmp_path, fake, monkeypatch):
    seen = {}
    monkeypatch.setattr(algorithm, "run", lambda method, pol, items, emit, grade, rng, t0, start=0:
                        seen.update(method=method, start=start) or {"method": method, "steps": start})
    save = tmp_path / "prev" / "step-7"
    save.mkdir(parents=True)
    checkpoints.write_meta(str(save), 7)
    rows = [{"prompt": [{"role": "user", "content": "q"}], "completion": [{"role": "assistant", "content": "a"}]}]
    monkeypatch.setattr(gpu_train, "completion_ids", lambda tok, p, a, thinking=False: ([1], [2]))
    out = gpu_train.run({**SPEC, "method": "rl", "max_tokens": 4096,
                         "extra": {"resume_dir": str(save.parent), "steps": 10, "max_new_tokens": 8}}, rows,
                        str(tmp_path / "out"), lambda e: None, grade=lambda p, a, r: 1.0)
    assert seen == {"method": "rl", "start": 7} and out["resumed_from"] == 7
    assert fake[0].s["steps"] == 10  # the total stays the planned one: the schedule goes on, it does not restart


class LoopPol:
    def __init__(self, spec):
        self.spec, self.lrs, self.sampled, self.rounds_done = spec, [], 0, 0

    def stop(self):
        return False

    def sample(self, prompts, k, temperature, max_new):
        self.sampled += 1
        return [[[5, 9], [6]] for _ in prompts]

    def finished(self, ids):
        return True

    def decode(self, ids):
        return "right" if ids == [5, 9] else "wrong"

    def set_lr(self, lr):
        self.lrs.append(lr)

    def step(self, seqs, advs):
        return 0.0


ITEMS = [{"p": [1], "text": "q", "reference": "right"}]
GRADE = staticmethod(lambda p, a, r: 1.0 if a == "right" else 0.0)


def test_resumed_rl_goes_on_at_the_learning_rate_it_had_reached():
    s = {**algorithm.DEFAULTS["rl"], "steps": 4, "prompts_per_step": 1, "samples": 2, "max_new_tokens": 4}
    pol = LoopPol({"learning_rate": 1e-4})
    out = algorithm.rl(pol, ITEMS, s, lambda e: None, GRADE, random.Random(0), 0.0, start=2)
    assert pol.lrs == [algorithm.cosine(2, 4, 1e-4, warmup=0.0), algorithm.cosine(3, 4, 1e-4, warmup=0.0)]
    assert out["steps"] == 4


def test_resumed_opd_goes_on_at_the_learning_rate_it_had_reached():
    class Opd(LoopPol):
        def load_teacher(self, t):
            pass

        def drop_teacher(self):
            pass

        def token_logprobs(self, seqs, teacher=False):
            return [[0.0] * len(c) for _, c in seqs]

    s = {**algorithm.DEFAULTS["opd"], "steps": 3, "prompts_per_step": 1, "samples": 1, "max_new_tokens": 4,
         "teacher": "t"}
    pol = Opd({"learning_rate": 1e-4})
    algorithm.opd(pol, ITEMS, s, lambda e: None, None, random.Random(0), 0.0, start=2)
    assert pol.lrs == [algorithm.cosine(2, 3, 1e-4, warmup=0.0)]


def test_resumed_rejection_skips_the_rounds_its_save_finished():
    s = {**algorithm.DEFAULTS["rejection"], "rounds": 3, "samples": 2, "keep": 1, "max_new_tokens": 4}
    pol = LoopPol({"learning_rate": 1e-4, "batch_size": 1})
    pol.rounds_done = 2
    out = algorithm.rejection(pol, ITEMS, s, lambda e: None, GRADE, random.Random(0), 0.0, start=2)
    assert pol.sampled == 1 and [h["round"] for h in out["rounds"]] == [3]
    assert out["steps"] == 3 and pol.rounds_done == 3
    fresh = LoopPol({"learning_rate": 1e-4, "batch_size": 1})
    algorithm.rejection(fresh, ITEMS, s, lambda e: None, GRADE, random.Random(0), 0.0)
    assert fresh.sampled == 3 and fresh.rounds_done == 3


def test_the_sampler_keeps_one_policy_copy_on_disk(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_train.tempfile, "gettempdir", lambda: str(tmp_path))

    class Model:
        def save_pretrained(self, d):
            os.makedirs(d, exist_ok=True)

    pol = type("P", (), {})()
    pol.version, pol.vllm, pol.lora_dir, pol.model = 0, object(), None, Model()
    for _ in range(3):
        gpu_train.Policy.sync(pol)
    root = tmp_path / "opentrain-policy" / str(os.getpid())
    assert sorted(os.listdir(root)) == ["3"] and pol.lora_dir == str(root / "3")
