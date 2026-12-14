"""RL with pi on Harbor tasks, on Tinker, and SFT rendering on Tinker, against fakes: the worker's real loop
(rollouts by pi through ``sample_harbor``, masking, Dr. GRPO advantages, importance sampling, the empty-adapter
guard, the dry run) and the renderer choice. What Tinker, Harbor and pi do themselves is faked; nothing is
billed."""

from __future__ import annotations

import json
import sys
import types

import pytest
from test_tinker_loop import Datum, Future, ModelInput, Params, Tok

from opentrain.kernel.plugs import Attempt, TrainSpec
from opentrain.recipes.backends import JobStore
from opentrain.recipes.backends import harbor_rl as hr
from opentrain.recipes.backends import tinker as tb
from opentrain.recipes.backends import tinker_worker as tw


def att(task, passed, error=None, msgs=True):
    m = [{"role": "user", "content": f"fix {task}"}, {"role": "assistant", "content": "done"}] if msgs else []
    return Attempt(task_id=task, model="m", passed=passed, seconds=1.0, tokens_in=100, tokens_out=10, messages=m,
                   error=error, settings={"scaffold": "pi"})


def test_infrastructure_failures_are_masked_and_flat_groups_carry_no_signal():
    attempts = [att("a", True), att("a", False), att("a", None, error="container did not build"),
                att("b", True), att("b", True),  # always passes: no signal
                att("c", False, error="verifier crashed"), att("c", False)]  # one graded: no signal
    scored, counts = hr.advantages(attempts)
    assert counts == {"masked": 2, "timed_out": 0, "flat_tasks": 2, "tasks": 3}
    assert sorted(round(a, 3) for _, a in scored) == [-0.5, 0.5]  # reward minus the task's mean, task a only
    assert {x.task_id for x, _ in scored} == {"a"}


def test_an_attempt_stopped_mid_step_is_cut_at_its_last_model_turn(tmp_path):
    trial = tmp_path / "trial"
    (trial / "agent").mkdir(parents=True)
    (trial / "agent" / "trajectory.json").write_text(json.dumps({"steps": [
        {"source": "user", "message": "fix the bug"},
        {"source": "agent", "message": "", "tool_calls": [{"tool_call_id": "c1", "function_name": "bash",
                                                           "arguments": {"command": "pytest"}}],
         "observation": {"results": [{"source_call_id": "c1", "content": "1 failed"}]}}]}))
    a = att("t", False, msgs=False)
    a.settings["trial"] = str(trial)
    msgs = hr.transcript(a)
    assert msgs[-1]["role"] == "assistant" and msgs[-1]["tool_calls"][0]["function"]["name"] == "bash"
    assert not any(m["role"] == "tool" for m in msgs)  # the trailing tool output is cut, the call is kept


@pytest.fixture
def world(monkeypatch, tmp_path):
    w = {"steps": [], "adam": [], "rollouts": [], "finished": False, "outcomes": None}

    class Training:
        def get_tokenizer(self):
            return Tok()

        def get_console_url(self):
            return "console"

        def save_weights_for_sampler(self, name):
            return Future(types.SimpleNamespace(path=f"tinker://run/sampler_weights/{name}"))

        def save_weights_external(self, name):
            return Future(types.SimpleNamespace(path=f"tinker://run/weights/{name}"))

        def forward_backward(self, data, loss):
            w["steps"].append((loss, data))
            return Future(types.SimpleNamespace(metrics={"loss:sum": 0.3}))

        def optim_step(self, params):
            w["adam"].append(params)
            return Future(None)

    class Sampler:
        def compute_logprobs(self, model_input):
            return Future([None] + [-0.4] * (model_input.length - 1))

    class Service:
        def create_lora_training_client(self, **kw):
            return Future(Training())

        def create_sampling_client(self, model_path=None, base_model=None):
            return Future(Sampler())

    fake = types.ModuleType("tinker")
    fake.ServiceClient, fake.ModelInput, fake.Datum, fake.AdamParams = Service, ModelInput, Datum, Params
    monkeypatch.setitem(sys.modules, "tinker", fake)
    tasks = [types.SimpleNamespace(task_id=t) for t in ("a", "b")]
    monkeypatch.setattr(hr, "_tasks", lambda state, s: tasks)

    def sample_harbor(batch, ep, n, state, *, where, name, concurrent, **_):
        w["rollouts"].append({"model": ep.model, "base_url": ep.base_url, "key": ep.api_key_env, "where": where,
                              "tasks": [t.task_id for t in batch], "n": n})
        outcomes = w["outcomes"] or [True, False]
        return [att(t.task_id, outcomes[i % len(outcomes)]) for t in batch for i in range(n)]

    monkeypatch.setattr("opentrain.evals.sample.sample_harbor", sample_harbor)
    monkeypatch.setattr(hr, "token_rows", lambda msgs, tok, spec, log: [([1, 2, 3, 4], [0.0, 1.0, 1.0])])
    return w


def _job(tmp_path, **extra):
    spec = TrainSpec(base_model="Qwen/Qwen3.5-4B", data=tmp_path / "unused.jsonl", method="rl", learning_rate=1e-5,
                     extra={"environment": "harbor", "steps": 2, "prompts_per_step": 2, "samples": 2, **extra})
    store = JobStore(tmp_path / ".opentrain")
    job = store.new("tinker", spec, usd_per_mtok=tb.price_per_mtok(spec), prices=tb.loop_prices(spec))
    return store, job["job_id"]


def test_rl_rolls_out_with_pi_on_tinker_and_trains_every_step(world, tmp_path):
    store, jid = _job(tmp_path)
    tw.run(store, store.load(jid))  # the worker dispatches harbor jobs to run_harbor
    job = store.load(jid)
    assert job["state"] == "succeeded" and job["checkpoint"] == f"tinker://run/sampler_weights/{jid}"
    r0, r1 = world["rollouts"]
    assert r0["base_url"] == tb.OPENAI_BASE and r0["key"] == tb.KEY_ENV and r0["where"] == "docker"
    assert r0["model"].endswith(f"{jid}-step0") and r1["model"].endswith(f"{jid}-step1")  # current weights each step
    assert r0["n"] == 2 and len(r0["tasks"]) == 2
    # each round: one small update per task (its attempts together), the first round warming up
    assert [loss for loss, _ in world["steps"]] == ["importance_sampling"] * 4
    assert [p.learning_rate for p in world["adam"]] == pytest.approx([5e-6, 1e-5, 1e-5, 1e-5])
    for _, data in world["steps"]:
        for d in data:
            inp = d.loss_fn_inputs
            assert len(inp["target_tokens"]) == len(inp["logprobs"]) == len(inp["advantages"]) == 3
            assert inp["advantages"][0] == 0.0  # only the model's own tokens carry the advantage
    assert job["summary"]["agent"] == "pi" and job["summary"]["trained_steps"] == 2
    assert job["usage"]["sample"] == 2 * 2 * 2 * 10 and job["cost_usd"] > 0


def test_no_adapter_is_registered_when_no_step_had_signal(world, tmp_path):
    world["outcomes"] = [False]  # every attempt fails: every group is flat
    store, jid = _job(tmp_path)
    hr.run_harbor(store, store.load(jid))
    job = store.load(jid)
    assert job["state"] == "failed" and "no round trained" in job["error"] and not job.get("checkpoint")
    assert world["steps"] == []


def test_dry_run_plans_and_bills_nothing(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "tinker", None)  # any tinker import would fail the test
    monkeypatch.setattr(hr, "_tasks", lambda state, s: [types.SimpleNamespace(task_id="a")])
    store, jid = _job(tmp_path, dry_run=True)
    hr.run_harbor(store, store.load(jid))
    job = store.load(jid)
    assert job["state"] == "succeeded" and job["cost_usd"] == 0.0
    plan = job["summary"]["dry_run"]
    assert plan["steps"] == 2 and plan["attempts_per_step"] == 4 and plan["usd"] > 0


def test_harbor_rl_estimates_from_prices_and_launches_without_a_data_file(monkeypatch, tmp_path):
    spec = TrainSpec(base_model="Qwen/Qwen3.5-4B", data=tmp_path / "missing.jsonl", method="rl",
                     extra={"environment": "harbor", "steps": 1, "prompts_per_step": 1, "samples": 2,
                            "max_turns": 1, "context_tokens": 2000, "max_new_tokens": 1000})
    backend = tb.TinkerBackend(tmp_path / ".opentrain")
    # two attempts (RL needs two to compare): 2000 prefill, 2000 sample, 8000 train tokens at the 4B list prices
    assert backend.estimate(spec) == round((2000 * 0.33 + 2000 * 1.005 + 8000 * 0.737) / 1e6, 4)
    monkeypatch.setattr(backend, "available", lambda: (True, ""))
    monkeypatch.setattr(tb, "preflight", lambda *a, **k: None)
    monkeypatch.setattr(backend.store, "spawn", lambda *a, **k: None)
    assert backend.launch(spec)


def test_harbor_rl_runs_on_tinker_only():
    from opentrain.recipes.frameworks import check

    spec = TrainSpec(base_model="Qwen/Qwen3.5-4B", data="x", method="rl", extra={"environment": "harbor"})
    assert "rl" in check(spec, "tinker").harbor
    with pytest.raises(ValueError, match="Harbor tasks"):
        check(spec, "modal")


def test_the_base_model_is_called_on_tinker_by_its_saved_sampler_path(tmp_path):
    state = tmp_path / ".opentrain"
    assert tb.base_endpoint("Qwen/Qwen3.5-4B", state).model == "Qwen/Qwen3.5-4B"
    p = tb._base_file(state, "Qwen/Qwen3.5-4B")
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"path": "tinker://base/sampler_weights/b"}))
    ep = tb.base_endpoint("Qwen/Qwen3.5-4B", state)
    assert ep.model == "tinker://base/sampler_weights/b" and ep.base_url == tb.OPENAI_BASE


# ---------------------------------------------------------------- SFT rendering on Tinker


class FakeRenderer:
    """Renders a conversation as its messages' characters. ``drift`` makes an earlier assistant turn render
    differently once a later turn follows (as a reasoning template that drops old thinking does)."""

    has_extension_property = False

    def __init__(self, drift):
        self.drift = drift

    def create_conversation_prefix_with_tools(self, tools, system):
        return [{"role": "system", "content": system}]

    def tokens(self, conv):
        out = []
        for i, m in enumerate(conv):
            text = m["content"]
            if self.drift and m["role"] == "assistant" and i < len(conv) - 1:
                text = text.upper()
            out += [ord(c) for c in text]
        return out


def _fake_cookbook(monkeypatch, drift):
    renderers = types.ModuleType("tinker_cookbook.renderers")
    renderers.TrainOnWhat = types.SimpleNamespace(ALL_ASSISTANT_MESSAGES="all", CUSTOMIZED="custom", LAST_ASSISTANT_MESSAGE="last")
    renderers.ToolCall = types.SimpleNamespace(FunctionBody=dict)
    renderers.get_renderer = lambda name, tok, model_name=None: FakeRenderer(drift)
    renderers.get_renderer.__doc__ = '``"qwen3_5"`` ``"qwen3_5_disable_thinking"``'
    renderers.get_registered_renderer_names = lambda: []
    model_info = types.ModuleType("tinker_cookbook.model_info")
    model_info.get_recommended_renderer_name = lambda family: "qwen3_5"
    data = types.ModuleType("tinker_cookbook.supervised.data")
    data.conversation_to_datum = lambda conv, r, max_length, train_on_what, reduction="mean": types.SimpleNamespace(
        model_input=ModelInput(r.tokens(conv)), what=train_on_what)
    pkg = types.ModuleType("tinker_cookbook")
    pkg.renderers, pkg.model_info = renderers, model_info
    for name, mod in {"tinker_cookbook": pkg, "tinker_cookbook.renderers": renderers,
                      "tinker_cookbook.model_info": model_info, "tinker_cookbook.supervised": types.ModuleType("s"),
                      "tinker_cookbook.supervised.data": data}.items():
        monkeypatch.setitem(sys.modules, name, mod)


ROW = {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u1"},
                    {"role": "assistant", "content": "a1"}, {"role": "user", "content": "u2"},
                    {"role": "assistant", "content": "a2"}]}


def test_a_conversation_whose_turns_are_prefixes_trains_once(monkeypatch):
    _fake_cookbook(monkeypatch, drift=False)
    said = []
    spec = TrainSpec(base_model="Qwen/Qwen3.5-4B", data="x", method="sft")
    out = tw._cookbook_datums([ROW], Tok(), spec, said.append)
    assert [d.what for d in out] == ["custom"]
    assert "qwen3_5_disable_thinking" in said[0] and "1 conversations rendered once" in said[0]


def test_a_conversation_whose_turns_drift_trains_per_turn(monkeypatch):
    _fake_cookbook(monkeypatch, drift=True)
    said = []
    spec = TrainSpec(base_model="Qwen/Qwen3.5-4B", data="x", method="sft")
    out = tw._cookbook_datums([ROW], Tok(), spec, said.append)
    assert [d.what for d in out] == ["last", "last"]
    assert "1 per assistant turn" in said[0]


def test_the_no_thinking_renderer_is_chosen_unless_thinking_or_a_renderer_is_asked_for(monkeypatch):
    _fake_cookbook(monkeypatch, drift=False)
    base = TrainSpec(base_model="Qwen/Qwen3.5-4B", data="x", method="sft")
    assert tw.renderer_name(base, "Qwen/Qwen3.5-4B") == "qwen3_5_disable_thinking"
    thinking = TrainSpec(base_model="Qwen/Qwen3.5-4B", data="x", method="sft", extra={"thinking": True})
    assert tw.renderer_name(thinking, "Qwen/Qwen3.5-4B") == "qwen3_5"
    chosen = TrainSpec(base_model="Qwen/Qwen3.5-4B", data="x", method="sft", extra={"renderer": "qwen3_5"})
    assert tw.renderer_name(chosen, "Qwen/Qwen3.5-4B") == "qwen3_5"


def test_the_sft_estimate_counts_the_rendered_tokens(monkeypatch, tmp_path):
    _fake_cookbook(monkeypatch, drift=False)
    monkeypatch.setattr(tw, "missing_modules", lambda *names: [])
    data = tmp_path / "train.jsonl"
    data.write_text(json.dumps(ROW) + "\n")
    spec = TrainSpec(base_model="Qwen/Qwen3.5-4B", data=data, method="sft", epochs=1)
    n = tw.rendered_tokens(spec, [ROW], tokenizer=Tok())
    assert n == len("su1a1u2a2")
    monkeypatch.setattr(tw, "rendered_tokens", lambda spec, rows, tokenizer=None: 1_000_000)
    assert tb.TinkerBackend(tmp_path / ".opentrain").estimate(spec) == 0.737  # rendered tokens x the 4B price


def test_rl_run_is_one_recipe_whichever_trainer_runs_it(monkeypatch, tmp_path):
    """On Tinker, rl_run starts the same recipe as a Tinker job, with the recipe's names and checks."""
    import asyncio

    from opentrain.kernel.tool import ToolError
    from opentrain.kernel.tools import train as T

    ctx = types.SimpleNamespace(project=types.SimpleNamespace(state=tmp_path), session_id="s")
    monkeypatch.setattr(T, "_server", lambda c: types.SimpleNamespace(tf=types.SimpleNamespace(
        trainer="tinker", base_model="Qwen/Qwen3.5-4B")))
    monkeypatch.setattr(T, "need_model", lambda c: None)
    monkeypatch.setattr("opentrain.data.tasks.rl_ready", lambda state: ["a", "b", "c"])
    seen = {}

    async def job_start(c, **kw):
        seen.update(kw)
        return "started"

    monkeypatch.setattr(T, "job_start", job_start)
    assert asyncio.run(T.rl_run(ctx, rounds=3, tasks_per_round=2, attempts=4, timeouts={"a": "skip"})) == "started"
    assert seen["method"] == "rl" and seen["learning_rate"] == 4e-5  # by model size
    x = seen["extra"]
    assert x["environment"] == "harbor" and (x["rounds"], x["tasks_per_round"], x["attempts"]) == (3, 2, 4)
    assert x["tasks"] == ["a", "b", "c"] and x["timeouts"] == {"a": "skip"} and x["calibrate"]
    with pytest.raises(ToolError, match="fail or skip"):
        asyncio.run(T.rl_run(ctx, timeouts="ignore"))
    monkeypatch.setattr(T, "_server", lambda c: types.SimpleNamespace(tf=types.SimpleNamespace(trainer="runpod")))
    with pytest.raises(ToolError, match="Modal or Tinker"):
        asyncio.run(T.rl_run(ctx))
