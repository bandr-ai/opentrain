"""Rejection sampling, OPD and RL on Tinker, against a fake Tinker client: the worker's real code, the shared
recipes, the job file, the prices. What Tinker itself computes (the loss, the sampler) is faked."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from opentrain.kernel.plugs import TrainSpec
from opentrain.recipes.backends import JobStore
from opentrain.recipes.backends import tinker as tb
from opentrain.recipes.backends import tinker_worker as tw


class Future:
    def __init__(self, value):
        self.value = value

    def result(self):
        return self.value


class ModelInput:
    def __init__(self, ids):
        self.ids = list(ids)
        self.length = len(self.ids)

    @classmethod
    def from_ints(cls, ids):
        return cls(ids)

    def to_ints(self):
        return list(self.ids)


class Params:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class Datum:
    def __init__(self, model_input, loss_fn_inputs):
        self.model_input, self.loss_fn_inputs = model_input, loss_fn_inputs


class Tok:
    """Characters as token ids; the chat template is the user's text then ``=``."""
    eos_token_id = 0

    def __init__(self, shift=0):
        self.shift = shift

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, enable_thinking=False):
        return [ord(ch) + self.shift for m in messages for ch in m["content"]] + [ord("=")]

    def encode(self, text, add_special_tokens=False):
        return [ord(ch) + self.shift for ch in text]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids if i)


ANSWERS = {"1+1": ["2", "3"], "2+2": ["4", "5"]}  # one right, one wrong per prompt: RL has signal


class Sampler:
    def __init__(self, world, teacher=False, tok=None):
        self.world, self.teacher, self.tok = world, teacher, tok or Tok()

    def get_tokenizer(self):
        return self.tok

    def sample(self, prompt, num_samples, sampling_params):
        self.world["sampled"].append(sampling_params)
        text = "".join(chr(i) for i in prompt.ids[:-1])
        outs = (ANSWERS[text] * num_samples)[:num_samples]
        seqs = [types.SimpleNamespace(tokens=[ord(a), 0], logprobs=[-0.5, -0.1]) for a in outs]
        return Future(types.SimpleNamespace(sequences=seqs))

    def compute_logprobs(self, model_input, prompt_logprobs_last_n=None):
        self.world["scored"].append((self.teacher, model_input.ids))
        return Future([None] + [-0.2 if self.teacher else -0.7] * (model_input.length - 1))


class Training:
    def __init__(self, world):
        self.world = world

    def get_tokenizer(self):
        return Tok()

    def get_console_url(self):
        return "console"

    def forward_backward(self, data, loss):
        self.world["steps"].append((loss, data))
        return Future(types.SimpleNamespace(metrics={"loss:sum": 0.25}))

    def optim_step(self, params):
        self.world["adam"].append(params)
        return Future(None)

    def save_weights_and_get_sampling_client(self, name=None):
        self.world["samplers"] += 1
        return Future(Sampler(self.world))

    def save_weights_for_sampler(self, name):
        return Future(types.SimpleNamespace(path=f"tinker://run/sampler_weights/{name}"))

    def save_weights_external(self, name):
        return Future(types.SimpleNamespace(path=f"tinker://run/weights/{name}"))


@pytest.fixture
def world(monkeypatch):
    w = {"steps": [], "adam": [], "sampled": [], "scored": [], "samplers": 0, "lora": None, "teacher_tok": Tok()}

    class Service:
        def create_lora_training_client(self, **kw):
            w["lora"] = kw
            return Future(Training(w))

        def create_sampling_client(self, base_model=None, model_path=None):
            return Future(Sampler(w, teacher=True, tok=w["teacher_tok"]))

    fake = types.ModuleType("tinker")
    fake.ServiceClient, fake.ModelInput, fake.Datum = Service, ModelInput, Datum
    fake.SamplingParams = fake.AdamParams = Params
    monkeypatch.setitem(sys.modules, "tinker", fake)
    monkeypatch.setattr(tw, "missing_modules", lambda *names: list(names))  # the HF-template prompt path
    return w


def _job(tmp_path, method, **extra):
    data = tmp_path / "train.jsonl"
    rows = [{"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": ANSWERS[q][0]}]}
            for q in ANSWERS]
    data.write_text("\n".join(json.dumps(r) for r in rows))
    grader = {"type": "exact"}
    spec = TrainSpec(base_model="Qwen/Qwen3.5-4B", data=data, method=method, learning_rate=1e-4, batch_size=2,
                     extra={"grader": grader, "steps": 2, "prompts_per_step": 2, "samples": 2, "rounds": 1,
                            "max_new_tokens": 4, **extra})
    store = JobStore(tmp_path / ".opentrain")
    job = store.new("tinker", spec, usd_per_mtok=tb.price_per_mtok(spec), prices=tb.loop_prices(spec))
    return store, job["job_id"]


def test_rl_on_tinker_trains_every_step_with_importance_sampling_and_samples_the_new_weights(world, tmp_path):
    store, jid = _job(tmp_path, "rl")
    tw.run_loop(store, store.load(jid))
    job = store.load(jid)
    assert job["state"] == "succeeded" and job["checkpoint"] == f"tinker://run/sampler_weights/{jid}"
    assert [loss for loss, _ in world["steps"]] == ["importance_sampling"] * 2
    assert world["samplers"] == 3  # the starting weights, then fresh weights after each of the 2 steps
    for _, data in world["steps"]:
        tokens = sum(sum(1 for a in d.loss_fn_inputs["advantages"] if a) for d in data)
        for d in data:
            inp = d.loss_fn_inputs
            assert len(inp["target_tokens"]) == len(inp["logprobs"]) == len(inp["advantages"])
            assert inp["logprobs"][-2:] == [-0.5, -0.1]  # the sampler's own logprobs anchor the ratio
            adv = [a for a in inp["advantages"] if a]
            assert all(abs(abs(a) * tokens - 0.5) < 1e-9 for a in adv)  # reward minus the group mean, / tokens
    assert all(p.beta2 == 0.99 and p.grad_clip_norm == 1.0 for p in world["adam"])  # Adam as the GPU loop runs it
    assert job["reward"] == 0.5 and job["cost_usd"] > 0
    assert job["usage"]["sample"] == 2 * 2 * 2 * 2  # steps x prompts x samples x tokens


def test_rejection_on_tinker_trains_on_the_passing_answers_with_cross_entropy(world, tmp_path):
    store, jid = _job(tmp_path, "rejection", keep=1)
    tw.run_loop(store, store.load(jid))
    assert store.load(jid)["state"] == "succeeded"
    (loss, data), = world["steps"]
    assert loss == "cross_entropy"
    assert sorted(chr(d.loss_fn_inputs["target_tokens"][-2]) for d in data) == ["2", "4"]  # only the right ones
    assert abs(sum(sum(d.loss_fn_inputs["weights"]) for d in data) - 1.0) < 1e-9  # token mean over the batch


def test_opd_on_tinker_pushes_the_student_toward_the_teacher_token_by_token(world, tmp_path):
    store, jid = _job(tmp_path, "opd", teacher="Qwen/Qwen3.5-397B-A17B")
    tw.run_loop(store, store.load(jid))
    assert store.load(jid)["state"] == "succeeded"
    assert any(teacher for teacher, _ in world["scored"])
    # the first step has the sampler's own logprobs; later ones read the trained student's again on the same answers
    for (_, data), student in zip(world["steps"], ([-0.5, -0.1], [-0.7, -0.7])):
        tokens = sum(len([a for a in d.loss_fn_inputs["advantages"] if a]) for d in data)
        for d in data:
            adv = d.loss_fn_inputs["advantages"][-2:]
            assert adv == pytest.approx([(-0.2 - s) / tokens for s in student])  # teacher minus student
            assert d.loss_fn_inputs["logprobs"][-2:] == student  # the ratio is taken from the same weights


def test_opd_refuses_a_teacher_that_tokenizes_differently(world, tmp_path):
    world["teacher_tok"] = Tok(shift=1)
    store, jid = _job(tmp_path, "opd", teacher="Qwen/Qwen3.5-397B-A17B")
    with pytest.raises(ValueError, match="tokenizes differently"):
        tw.run_loop(store, store.load(jid))
    assert not world["steps"]


def test_attention_only_lora_reaches_tinker(world, tmp_path):
    store, jid = _job(tmp_path, "rl", lora_target="attention")
    tw.run_loop(store, store.load(jid))
    assert world["lora"]["train_mlp"] is False and world["lora"]["train_unembed"] is False


def test_a_cancel_stops_the_loop_without_a_checkpoint(world, tmp_path):
    store, jid = _job(tmp_path, "rl")
    store.request_cancel(jid)
    tw.run_loop(store, store.load(jid))
    job = store.load(jid)
    assert job["state"] == "cancelled" and not job.get("checkpoint") and not world["steps"]


def test_agent_traces_are_refused_for_sampling_methods(world, tmp_path):
    store, jid = _job(tmp_path, "rl")
    path = Path(store.load(jid)["spec"]["data"])
    path.write_text(json.dumps({"messages": [{"role": "user", "content": "x"},
                                             {"role": "assistant", "content": "", "tool_calls": [{}]}]}))
    with pytest.raises(ValueError, match="single-turn"):
        tw.run_loop(store, store.load(jid))


def test_the_estimate_prices_sampling_and_the_teacher_not_just_training(tmp_path):
    store, jid = _job(tmp_path, "rl")
    spec = TrainSpec(**{**store.load(jid)["spec"], "data": Path(store.load(jid)["spec"]["data"])})
    rl = tb.TinkerBackend(tmp_path).estimate(spec)
    train_only = sum(v * tb.loop_prices(spec)["train"] for k, v in
                     tb.loop_tokens(spec, 10, 2).items() if k == "train") / 1e6
    assert rl > train_only > 0
    opd = TrainSpec(**{**spec.__dict__, "method": "opd", "extra": {**spec.extra, "teacher": "Qwen/Qwen3.5-397B-A17B"}})
    assert "teacher_prefill" in tb.loop_prices(opd)
    with pytest.raises(ValueError, match="no Tinker sampling price"):
        tb.loop_prices(TrainSpec(**{**spec.__dict__, "base_model": "someone/unpriced", "extra": {"usd_per_mtok": 1}}))
