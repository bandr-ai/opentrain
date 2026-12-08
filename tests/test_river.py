"""River as a trainer, against a fake ``river_client``: the worker's real code, the shared recipes, the job file,
the prices, registration and serving. What River itself computes (the loss, the sampler) is faked; the fake
follows river-client 0.24.0's signatures."""

from __future__ import annotations

import json
import sys
import types

import pytest

from opentrain.kernel.plugs import TrainSpec
from opentrain.recipes.backends import JobStore, get_backend
from opentrain.recipes.backends import river as rb
from opentrain.recipes.backends import river_worker as rw

ANSWERS = {"1+1": ["2", "3"], "2+2": ["4", "5"]}  # one right, one wrong per prompt: RL has signal


class Tok:
    """Characters as token ids."""

    def __init__(self, shift=0):
        self.shift = shift

    def encode(self, text, add_special_tokens=False):
        return [ord(ch) + self.shift for ch in text]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids if i)


class Example:
    def __init__(self, ids, weights):
        self.ids, self.weights = ids, weights

    def to_dict(self):
        w = self.weights[1:] + [0.0]
        total = sum(w) or 1.0
        return {"input_ids": self.ids, "attention_mask": [1] * len(self.ids), "weights": [x / total for x in w]}


class Renderer:
    def __init__(self, tok=None):
        self.tokenizer = tok or Tok()

    def build_prompt_str(self, messages, tools=None):
        return "".join(m["content"] for m in messages) + "="

    def get_stop_strings(self):
        return ["<end>"]

    def build_training_example(self, messages, train_on=None, max_length=None, tools=None):
        ids, weights = [], []
        for m in messages:
            t = self.tokenizer.encode(m["content"])
            ids += t
            weights += [1.0 if m["role"] == "assistant" else 0.0] * len(t)
        return Example(ids[:max_length], weights[:max_length])


class Model:
    def __init__(self, world):
        self.world, self.training_run_id, self.tokenizer = world, "run1", None

    def sample(self, prompt_token_ids=None, num_samples=1, max_tokens=256, temperature=1.0, stop=None,
               return_prompt_logprobs=False, **kw):
        out = []
        for ids in prompt_token_ids:
            if return_prompt_logprobs:
                self.world["scored"].append((False, ids))
                out.append([types.SimpleNamespace(tokens=[0], logprobs=[0.0], prompt_logprobs=[None] + [-0.7] * (len(ids) - 1))])
                continue
            self.world["sampled"].append({"stop": stop, "max_tokens": max_tokens})
            text = "".join(chr(i) for i in ids[:-1])
            outs = (ANSWERS[text] * num_samples)[:num_samples]
            out.append([types.SimpleNamespace(tokens=[ord(a), 0], logprobs=[-0.5, -0.1]) for a in outs])
        return out

    def forward_backward(self, data, loss_fn="cross_entropy", **kw):
        self.world["steps"].append((loss_fn, data))
        return types.SimpleNamespace(metrics={"loss": 0.25}, logprobs=None)

    def optim_step(self, lr, **kw):
        self.world["adam"].append({"lr": lr, **kw})
        return types.SimpleNamespace(metrics={}, policy_version=None)

    def save_weights(self, name, mode="training", **kw):
        self.world["saved"].append(mode)
        return types.SimpleNamespace(path=f"river://run1/sampler_weights/{name}", step=0, checkpoint_type=mode)


class Session:
    def __init__(self, world):
        self.world = world

    def create_model(self, base_model, lora=None, tokenizer=None, **kw):
        self.world["lora"] = lora
        return Model(self.world)

    def sample(self, base_model=None, prompt_token_ids=None, max_tokens=1, return_prompt_logprobs=False, **kw):
        out = []
        for ids in prompt_token_ids:
            self.world["scored"].append((base_model, ids))
            out.append([types.SimpleNamespace(tokens=[0], logprobs=[0.0], prompt_logprobs=[None] + [-0.2] * (len(ids) - 1))])
        return out


@pytest.fixture
def world(monkeypatch):
    w = {"steps": [], "adam": [], "sampled": [], "scored": [], "saved": [], "lora": None, "closed": 0,
         "teacher_tok": Tok()}

    class SessionCM:
        def __enter__(self):
            return Session(w)

        def __exit__(self, *a):
            w["closed"] += 1

    class Client:
        def __init__(self, api_key, **kw):
            w["key"] = api_key

        def session(self, **tags):
            w["tags"] = tags
            return SessionCM()

        def close(self):
            w["closed"] += 1

    river = types.ModuleType("river_client")
    river.Client = Client
    river.LoraConfig = lambda **kw: kw
    renderers = types.ModuleType("river_client.renderers")
    renderers.get_renderer = lambda name, **kw: Renderer(w["teacher_tok"] if "397B" in name else Tok())
    renderers.TrainOnWhat = types.SimpleNamespace(ALL_ASSISTANT="all_assistant", LAST_ASSISTANT="last_assistant")
    river.renderers = renderers
    monkeypatch.setitem(sys.modules, "river_client", river)
    monkeypatch.setitem(sys.modules, "river_client.renderers", renderers)
    monkeypatch.setenv("RIVER_API_KEY", "rv_test")
    return w


def _job(tmp_path, method, base="Qwen/Qwen3.5-9B", **extra):
    data = tmp_path / "train.jsonl"
    rows = [{"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": ANSWERS[q][0]}]}
            for q in ANSWERS]
    data.write_text("\n".join(json.dumps(r) for r in rows))
    spec = TrainSpec(base_model=base, data=data, method=method, learning_rate=1e-4, batch_size=2,
                     extra={"grader": {"type": "exact"}, "steps": 2, "prompts_per_step": 2, "samples": 2, "rounds": 1,
                            "max_new_tokens": 4, **extra})
    store = JobStore(tmp_path / ".opentrain")
    prices = rb.loop_prices(spec) if method != "sft" else None
    job = store.new("river", spec, usd_per_mtok=rb.price_per_mtok(spec), **({"prices": prices} if prices else {}))
    return store, job["job_id"]


def test_sft_on_river_trains_the_answers_and_saves_an_inference_checkpoint(world, tmp_path):
    store, jid = _job(tmp_path, "sft")
    rw.run(store, store.load(jid))
    job = store.load(jid)
    assert job["state"] == "succeeded" and job["checkpoint"] == f"river://run1/sampler_weights/{jid}"
    assert world["saved"] == ["inference"] and world["closed"] == 2  # session and client both closed
    assert world["key"] == "rv_test" and world["tags"]["job"] == jid
    loss, data = world["steps"][0]
    assert loss == "cross_entropy" and all(abs(sum(d["weights"]) - 1) < 1e-9 for d in data)
    assert job["tokens"] == 8 * job["spec"]["epochs"] and job["loss"] == 0.25  # 2 examples x 4 tokens an epoch


def test_rl_on_river_uses_importance_sampling_with_pre_shifted_fields(world, tmp_path):
    store, jid = _job(tmp_path, "rl")
    rw.run(store, store.load(jid))
    job = store.load(jid)
    assert job["state"] == "succeeded" and [loss for loss, _ in world["steps"]] == ["importance_sampling"] * 2
    for _, data in world["steps"]:
        tokens = sum(sum(1 for a in d["advantages"] if a) for d in data)
        for d in data:
            n = len(d["input_ids"])
            assert len(d["old_logprobs"]) == len(d["advantages"]) == n
            # the 2 completion tokens sit at positions n-3, n-2 (each predicted one position earlier); the last is 0
            assert d["old_logprobs"][-3:] == [-0.5, -0.1, 0.0] and d["advantages"][-1] == 0.0
            adv = [a for a in d["advantages"] if a]
            assert all(abs(abs(a) * tokens - 0.5) < 1e-9 for a in adv)
    assert all(a["beta2"] == 0.99 and a["grad_clip_norm"] == 1.0 for a in world["adam"])
    assert all(s["stop"] == ["<end>"] for s in world["sampled"])
    assert job["reward"] == 0.5 and job["usage"]["sample"] == 2 * 2 * 2 * 2


def test_rejection_on_river_trains_the_passing_answers_with_cross_entropy(world, tmp_path):
    store, jid = _job(tmp_path, "rejection")
    rw.run(store, store.load(jid))
    assert store.load(jid)["state"] == "succeeded"
    loss, data = world["steps"][0]
    assert loss == "cross_entropy"
    for d in data:
        assert len(d["weights"]) == len(d["input_ids"]) and d["weights"][-1] == 0.0


def test_opd_on_river_scores_with_the_teacher_and_refuses_a_different_tokenizer(world, tmp_path):
    store, jid = _job(tmp_path, "opd", teacher="Qwen/Qwen3.5-397B-A17B-FP8")
    rw.run(store, store.load(jid))
    assert store.load(jid)["state"] == "succeeded"
    assert any(who == "Qwen/Qwen3.5-397B-A17B-FP8" for who, _ in world["scored"])
    world["teacher_tok"] = Tok(shift=1)
    store, jid = _job(tmp_path, "opd", teacher="Qwen/Qwen3.5-397B-A17B-FP8")
    with pytest.raises(ValueError, match="tokenizes differently"):
        rw.run(store, store.load(jid))


def test_attention_only_lora_reaches_river(world, tmp_path):
    store, jid = _job(tmp_path, "sft", lora_target="attention")
    rw.run(store, store.load(jid))
    assert world["lora"] == {"rank": 32, "train_attn": True, "train_mlp": False, "train_unembed": False}


def test_a_cancel_stops_the_loop_without_a_checkpoint(world, tmp_path):
    store, jid = _job(tmp_path, "rl")
    store.request_cancel(jid)
    rw.run(store, store.load(jid))
    assert store.load(jid)["state"] == "cancelled" and world["saved"] == []


def test_prices_come_from_rivers_table_and_an_unknown_model_is_refused(tmp_path):
    data = tmp_path / "d.jsonl"
    data.write_text(json.dumps({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}))
    spec = TrainSpec(base_model="Qwen/Qwen3.6-35B-A3B-FP8", data=data, method="rl", extra={"grader": {"type": "exact"}})
    assert rb.loop_prices(spec) == {"train": 1.0, "prefill": 0.33, "sample": 0.82}
    assert get_backend("river", tmp_path).estimate(spec) > 0
    with pytest.raises(ValueError, match="no River training price"):
        rb.price_per_mtok(TrainSpec(base_model="nobody/model", data=data))


def test_river_is_registered_served_and_listed(tmp_path, monkeypatch):
    from opentrain.evals.registry import Version
    from opentrain.recipes.defaults import teacher_for
    from opentrain.recipes.frameworks import capabilities, framework_of
    from opentrain.serve.serving import endpoint_for

    cap = capabilities("river", "river")
    assert set(cap.methods) == {"sft", "rejection", "opd", "rl"}
    assert framework_of(TrainSpec(base_model="x", data=tmp_path), "river") == "river"
    assert teacher_for("Qwen/Qwen3.5-9B", "river") == "Qwen/Qwen3.5-397B-A17B-FP8"
    v = Version(version="v1", run_id=None, base_model="Qwen/Qwen3.5-9B", backend="river",
                checkpoint="river://run1/sampler_weights/j", serving={}, scores={}, decision="", created_at="")
    ep = endpoint_for(v)
    assert ep.base_url == "https://api.river.ai/v1" and ep.model == v.checkpoint and ep.api_key_env == "RIVER_API_KEY"
    monkeypatch.delenv("RIVER_API_KEY", raising=False)
    ok, why = get_backend("river", tmp_path).available()
    assert not ok and ("opentrain-cli[river]" in why or "RIVER_API_KEY" in why or "3.12" in why)
