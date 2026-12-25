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
from opentrain.recipes.backends import modal_backend as mb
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
    w = {"steps": [], "adam": [], "saves": [], "resumed": None, "sampler": None}

    class Training:
        def get_tokenizer(self):
            return Tok()

        def get_console_url(self):
            return "console"

        def save_state(self, name):
            w["saves"].append(name)
            return Future(types.SimpleNamespace(path=f"tinker://run/state/{name}"))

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

        def create_training_client_from_state_with_optimizer(self, path):
            w["resumed"] = path
            return Future(Training())

        def create_sampling_client(self, model_path=None, base_model=None):
            w["sampler"] = model_path or base_model
            return Future(Sampler())

    fake = types.ModuleType("tinker")
    fake.ServiceClient, fake.ModelInput, fake.Datum, fake.AdamParams = Service, ModelInput, Datum, Params
    monkeypatch.setitem(sys.modules, "tinker", fake)
    monkeypatch.setattr(hr, "token_rows", lambda msgs, tok, spec, log: [([1, 2, 3, 4], [0.0, 1.0, 1.0])])
    return w


def _job(tmp_path, scored, **extra):
    data = tmp_path / "rows.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in hr.rows_for(scored)))
    spec = TrainSpec(base_model="Qwen/Qwen3.5-4B", data=data, method="rl", learning_rate=1e-5,
                     extra={"environment": "attempts", "lrs": [5e-6, 1e-5], **extra})
    store = JobStore(tmp_path / ".opentrain")
    job = store.new("tinker", spec, usd_per_mtok=tb.price_per_mtok(spec), prices=tb.loop_prices(spec))
    return store, job["job_id"]


def test_one_update_trains_each_task_together_against_the_weights_that_sampled(world, tmp_path):
    scored, _ = hr.advantages([att("a", True), att("a", False), att("b", False), att("b", True)])
    store, jid = _job(tmp_path, scored)
    tw.run(store, store.load(jid))  # the worker dispatches attempts jobs to run_update
    job = store.load(jid)
    assert job["state"] == "succeeded" and job["checkpoint"] == f"tinker://run/sampler_weights/{jid}"
    assert world["resumed"] is None and world["sampler"] == "Qwen/Qwen3.5-4B"  # a fresh LoRA from the base
    assert [loss for loss, _ in world["steps"]] == ["importance_sampling"] * 2  # one small step per task
    assert [len(data) for _, data in world["steps"]] == [2, 2]
    assert [p.learning_rate for p in world["adam"]] == pytest.approx([5e-6, 1e-5])
    for _, data in world["steps"]:
        for d in data:
            inp = d.loss_fn_inputs
            assert len(inp["target_tokens"]) == len(inp["logprobs"]) == len(inp["advantages"]) == 3
            assert inp["advantages"][0] == 0.0  # only the model's own tokens carry the advantage
    assert job["resume"]["path"] == f"tinker://run/state/{jid}-step2"  # the next update goes on from here
    assert job["summary"]["updates"] == 2 and job["usage"]["train"] == job["usage"]["prefill"] == 4 * 4


def test_an_update_from_a_version_resumes_its_save_and_its_sampler(world, tmp_path):
    scored, _ = hr.advantages([att("a", True), att("a", False)])
    store, first = _job(tmp_path, scored)
    tw.run(store, store.load(first))
    _, nxt = _job(tmp_path, scored, resume_from=first, sampler=f"tinker://run/sampler_weights/{first}")
    tw.run(store, store.load(nxt))
    assert world["resumed"] == f"tinker://run/state/{first}-step1"  # one task: one small step
    assert world["sampler"] == f"tinker://run/sampler_weights/{first}"
    assert store.load(nxt)["resume"]["path"] == f"tinker://run/state/{nxt}-step2"  # steps count on


def test_an_update_is_priced_from_its_transcripts_and_needs_them(monkeypatch, tmp_path):
    long = att("a", True)
    long.messages[-1]["content"] = "x" * 400_000
    scored, _ = hr.advantages([long, att("a", False)])
    data = tmp_path / "rows.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in hr.rows_for(scored)))
    spec = TrainSpec(base_model="Qwen/Qwen3.5-4B", data=data, method="rl", extra={"environment": "attempts"})
    n = hr.update_tokens(hr.rows_for(scored))
    assert n > 100_000 and tb.TinkerBackend(tmp_path).estimate(spec) == round((n * 0.33 + n * 0.737) / 1e6, 4)
    backend = tb.TinkerBackend(tmp_path)
    monkeypatch.setattr(backend, "available", lambda: (True, ""))
    monkeypatch.setattr(tb, "preflight", lambda *a, **k: None)
    with pytest.raises(FileNotFoundError):
        backend.launch(TrainSpec(**{**spec.__dict__, "data": tmp_path / "missing.jsonl"}))


def test_an_update_from_attempts_runs_where_a_trainer_says_it_does():
    """Modal and Tinker both run rl_update, so both say so: the capability list is what `recipe backends` shows
    the agent and what rl_update checks, never a hard-coded pair of names."""
    from opentrain.recipes.frameworks import check

    spec = TrainSpec(base_model="Qwen/Qwen3.5-4B", data="x", method="rl", extra={"environment": "attempts"})
    assert "rl" in check(spec, "tinker").attempts and "rl" in check(spec, "modal").attempts
    with pytest.raises(ValueError, match="from scored attempts"):
        check(spec, "runpod")


def test_the_base_model_is_called_on_tinker_by_its_name(tmp_path):
    ep = tb.base_endpoint("Qwen/Qwen3.5-4B", tmp_path / ".opentrain")
    assert ep.model == "Qwen/Qwen3.5-4B" and ep.base_url == tb.OPENAI_BASE and ep.api_key_env == tb.KEY_ENV



def test_one_turn_failure_keeps_negative_weight():
    messages = [{"role": "user", "content": "fix"}, {"role": "assistant", "content": "done"}]
    attempts = [types.SimpleNamespace(task_id="x", messages=messages, passed=v, error=None, windows=[], settings={})
                for v in (True, False, False, False, None)]
    scored, counts = hr.advantages(attempts)
    assert counts["masked"] == 1
    assert [mb.sft_row(row)["advantage"] for row in hr.rows_for(scored)] == [.75, -.25, -.25, -.25]
    attempts[1].messages = messages[:1]
    with pytest.raises(ValueError, match="missing transcript"):
        hr.rows_for(scored)


def test_how_a_timeout_trains_is_a_setting_per_run_or_per_task():
    """fail (the default, as evals count it): a model that stalls to the cap is penalised. skip: left out and
    counted, for a cap tight for the task. Infrastructure errors are always left out."""
    attempts = [types.SimpleNamespace(task_id="x", passed=v, error=err, end_reason=end, windows=[], settings={})
                for v, err, end in [(True, None, "finished"), (False, "expired", "timed_out"),
                                    (None, "expired", "timed_out"), (False, "build failed", "environment"),
                                    (False, None, "finished"), (False, "too long", "out_of_tokens")]]
    scored, counts = hr.advantages(attempts)  # default: a timeout is a fail
    assert counts["masked"] == 1 and counts["timed_out"] == 0
    assert [a.end_reason for a, _ in scored].count("timed_out") == 2
    skip, counts = hr.advantages(attempts, timeouts="skip")
    assert counts["masked"] == 3 and counts["timed_out"] == 2
    assert [a.end_reason for a, _ in skip] == ["finished", "finished", "out_of_tokens"]  # its own failure counts
    assert [round(adv, 4) for _, adv in skip] == [0.6667, -0.3333, -0.3333]
    assert hr.masked_note(counts) == "3 masked (2 ran out of time, 1 errored or went ungraded; not counted as fails)"
    per_task = {"x": "skip", "*": "fail"}
    assert hr.timeout_rule(per_task, "x") == "skip" and hr.timeout_rule(per_task, "y") == "fail"
    assert hr.advantages(attempts, timeouts=per_task)[1]["timed_out"] == 2
    with pytest.raises(ValueError, match="fail or skip"):
        hr.timeout_rule("ignore", "x")


def test_efficiency_only_rewards_passes_and_masks_unknown_lengths():
    attempts = [types.SimpleNamespace(task_id="x", passed=v, tokens_out=n, error=None, windows=[], settings={})
                for v, n in [(True, 1024), (True, 16384), (True, 0), (False, 5)]]
    assert not hr.advantages(attempts[:2])[0]
    scored, counts = hr.advantages(attempts, efficiency=0.2)
    assert counts["masked"] == 1
    weights = [adv for _, adv in scored]
    assert sum(weights) == pytest.approx(0)
    assert weights[0] > weights[1] > 0 > weights[2]
    assert weights[0] - weights[2] == pytest.approx(0.975)
    assert weights[1] - weights[2] == pytest.approx(0.8)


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
