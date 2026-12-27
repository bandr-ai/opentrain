"""The Fireworks backend, end to end against a fake SDK: nothing here talks to Fireworks or spends."""

from __future__ import annotations

import json
import sys
import textwrap
import threading
import types
import urllib.error
import urllib.request

import pytest

from opentrain.kernel.llm import parse_ref
from opentrain.kernel.plugs import TrainSpec
from opentrain.recipes.backends import JobStore, fireworks, fireworks_worker

ROWS = [
    {"messages": [{"role": "system", "content": "Label it."}, {"role": "user", "content": f"ticket {i}"},
                  {"role": "assistant", "content": "billing" if i % 2 else "bug"}]}
    for i in range(5)
]


@pytest.fixture
def data(tmp_path):
    p = tmp_path / "train.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in ROWS) + "\n")
    return p


class CharChat:
    """``fireworks_chat.Chat`` with characters for tokens. What the real renderers do is checked in
    ``tests/live/test_fireworks_contract.py``, against the cookbook itself."""

    name, stop, stop_text = "chars", [0], ["<end>"]

    def __init__(self, *_):
        pass

    def examples(self, row):
        toks, weights = [], []
        for m in row["messages"]:
            text = f"<{m['role']}>" + (m.get("content") or "") + json.dumps(m.get("tool_calls") or "")
            toks += [ord(c) for c in text] + [0]
            on = m["role"] == "assistant" and m.get("train", True)
            weights += [float(on)] * (len(text) + 1)
        return [(toks, weights)]

    def prompt(self, messages, tools=None):
        return [ord(c) for c in "".join(f"<{m['role']}>{m['content']}" for m in messages)]

    def whole(self, tokens, stopped=True):
        return [*tokens, 0] if stopped and tokens[-1:] != [0] else list(tokens)

    def answer(self, tokens, stopped=True):
        text = "".join(chr(t) for t in tokens if t)
        if text.startswith("CALL"):
            return {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]}
        return {"role": "assistant", "content": text}


class Future:
    def __init__(self, value):
        self.value = value

    def result(self):
        return self.value


def sampling_params(**kw):
    """The SDK's client refuses token ids to stop at ("Tokenizer is required to convert integer stop token IDs")."""
    assert all(isinstance(s, str) for s in kw["stop"]), "stop must be text"
    return types.SimpleNamespace(**kw)


def fake_sdk(calls: list):
    class Datum:
        def __init__(self, model_input, loss_fn_inputs):
            self.model_input, self.loss_fn_inputs = model_input, loss_fn_inputs

    class ModelInput:
        @staticmethod
        def from_ints(ints):
            return list(ints)

    class AdamParams:
        def __init__(self, learning_rate):
            self.learning_rate = learning_rate

    class Training:
        def forward_backward(self, batch, loss):
            calls.append(("fb", len(batch), loss))
            return Future(types.SimpleNamespace(metrics={"loss:sum": 0.5}))

        def optim_step(self, adam):
            calls.append(("opt", adam.learning_rate))
            return Future(None)

        def save_weights_for_sampler(self, name):
            calls.append(("save", name))
            return Future(types.SimpleNamespace(path=f"acct/run-1/{name}"))

    class Service:
        training_session_name = "accounts/me/trainingSessions/ts-1"

        def __init__(self, api_key, base_url):
            calls.append(("service", base_url))

        def create_lora_training_client(self, base_model, rank, training_tier=None):
            calls.append(("client", base_model, rank, training_tier))
            return Training()

        def delete_training_session(self):
            calls.append(("delete",))

        def close(self):
            calls.append(("close",))

    sdk = types.SimpleNamespace(Datum=Datum, ModelInput=ModelInput, AdamParams=AdamParams,
                                FiretitanServiceClient=Service)
    return sdk


@pytest.fixture
def sdk(monkeypatch):
    calls: list = []
    mod = fake_sdk(calls)
    training = types.ModuleType("fireworks.training")
    training.sdk = mod
    fw = types.ModuleType("fireworks")
    fw.training = training
    monkeypatch.setitem(sys.modules, "fireworks", fw)
    monkeypatch.setitem(sys.modules, "fireworks.training", training)
    monkeypatch.setitem(sys.modules, "fireworks.training.sdk", mod)
    monkeypatch.setattr(fireworks_worker, "Chat", CharChat)
    monkeypatch.setattr(fireworks_worker, "promote", lambda jid, session, name, fid: "accounts/me/models/kept")
    monkeypatch.setenv("FIREWORKS_API_KEY", "fw-test")
    return calls


def new_job(store, spec, fid="qwen3p6-35b-a3b", tier="paid"):
    m, free = fireworks.MODELS[fid], tier == "free"
    return store.new("fireworks", spec, usd_per_mtok=0.0 if free else m.train,
                     usd_per_mtok_prefill=0.0 if free else m.prefill, usd_per_mtok_sample=0.0 if free else m.sample,
                     fireworks_model=fid, training_tier=tier, paid_estimate_usd=1.25)


def test_model_names_resolve_and_small_models_are_refused():
    assert fireworks.model_id("Qwen/Qwen3.6-35B-A3B") == "qwen3p6-35b-a3b"
    assert fireworks.model_id("accounts/fireworks/models/qwen3p6-35b-a3b") == "qwen3p6-35b-a3b"
    assert fireworks.model_id("fireworks/muse-glimmer-30b") == "muse-glimmer-30b"
    with pytest.raises(fireworks.FireworksError, match="trainer modal"):
        fireworks.model_id("Qwen/Qwen2.5-0.5B-Instruct")


def test_estimate_uses_the_training_price(tmp_path, data):
    spec = TrainSpec(base_model="Qwen/Qwen3.6-35B-A3B", data=data, epochs=2)
    est = fireworks.FireworksBackend(tmp_path).estimate(spec)
    assert 0 < est < 0.01


def test_worker_trains_saves_and_closes_the_session(tmp_path, data, sdk):
    store = JobStore(tmp_path)
    spec = TrainSpec(base_model="qwen3p6-35b-a3b", data=data, epochs=2, batch_size=2, lora_rank=8, learning_rate=2e-4)
    job = new_job(store, spec)
    fireworks_worker.run(store, store.load(job["job_id"]))
    done = store.load(job["job_id"])
    assert done["state"] == "succeeded" and done["progress"] == 1.0
    assert done["checkpoint"].startswith("fireworks-sampler://acct/run-1/ot-")
    assert len(done["checkpoint"].rsplit("/", 1)[-1]) <= 17
    assert done["cost_usd"] > 0 and done["tokens"] > 0
    assert ("client", "accounts/fireworks/models/qwen3p6-35b-a3b", 8, "paid") in sdk
    assert sum(1 for c in sdk if c[0] == "fb") == 6  # 3 steps x 2 epochs
    assert sdk[-2:] == [("delete",), ("close",)]


def test_cancel_stops_at_the_next_step_and_still_closes(tmp_path, data, sdk):
    store = JobStore(tmp_path)
    spec = TrainSpec(base_model="qwen3p6-35b-a3b", data=data, epochs=1, batch_size=2)
    job = new_job(store, spec)
    store.request_cancel(job["job_id"])
    fireworks_worker.run(store, store.load(job["job_id"]))
    assert store.load(job["job_id"])["state"] == "cancelled"
    assert not any(c[0] == "save" for c in sdk) and sdk[-2:] == [("delete",), ("close",)]


def test_the_free_models_train_free_unless_the_job_says_paid(tmp_path, data):
    est = fireworks.FireworksBackend(tmp_path).estimate
    for base in ("zai-org/GLM-5.3-Flash", "thinkingmachines/Inkling-2-Small"):
        assert est(TrainSpec(base_model=base, data=data)) == 0
        assert est(TrainSpec(base_model=base, data=data, extra={"training_tier": "paid"})) > 0
    with pytest.raises(ValueError, match="no free tier"):
        est(TrainSpec(base_model="qwen3p6-35b-a3b", data=data, extra={"training_tier": "free"}))
    with pytest.raises(ValueError, match="free or paid"):
        est(TrainSpec(base_model="glm-5p3-flash", data=data, extra={"training_tier": "cheap"}))
    with pytest.raises(ValueError, match="exceeds"):
        est(TrainSpec(base_model="glm-5p3-flash", data=data, max_tokens=300_000))


def test_launch_records_the_tier_and_its_prices(tmp_path, data, monkeypatch):
    b = fireworks.FireworksBackend(tmp_path)
    monkeypatch.setattr(b, "available", lambda: (True, ""))
    monkeypatch.setattr(fireworks, "runner", lambda: (["python"], {}))
    monkeypatch.setattr(b.store, "spawn", lambda *a, **k: 1)
    free = b.store.load(b.launch(TrainSpec(base_model="glm-5p3-flash", data=data)))
    assert (free["training_tier"], free["usd_per_mtok"], free["usd_per_mtok_sample"]) == ("free", 0, 0)
    assert free["paid_estimate_usd"] > 0
    paid = b.store.load(b.launch(TrainSpec(base_model="glm-5p3-flash", data=data, extra={"training_tier": "paid"})))
    assert (paid["training_tier"], paid["usd_per_mtok"]) == ("paid", 8.89)


def test_a_free_run_asks_for_the_free_tier_and_costs_nothing(tmp_path, data, sdk):
    store = JobStore(tmp_path)
    job = new_job(store, TrainSpec(base_model="glm-5p3-flash", data=data, epochs=1), "glm-5p3-flash", "free")
    fireworks_worker.run(store, store.load(job["job_id"]))
    done = store.load(job["job_id"])
    assert done["state"] == "succeeded" and done["cost_usd"] == 0 and done["tokens"] > 0
    assert [c[3] for c in sdk if c[0] == "client"] == ["free"]


def test_a_refused_free_run_fails_and_is_never_started_as_a_paid_one(tmp_path, data, sdk):
    asked = []

    def refuse(self, base_model, rank, training_tier=None):
        asked.append(training_tier)
        raise RuntimeError("maximum concurrent serverless training runs exceeded: in use 1, limit 1")

    sys.modules["fireworks.training.sdk"].FiretitanServiceClient.create_lora_training_client = refuse
    store = JobStore(tmp_path)
    job = new_job(store, TrainSpec(base_model="glm-5p3-flash", data=data), "glm-5p3-flash", "free")
    with pytest.raises(RuntimeError, match=r"in use 1, limit 1.*Nothing was billed.*training_tier to paid: about \$1.25"):
        fireworks_worker.run(store, store.load(job["job_id"]))
    assert asked == ["free"] and sdk[-2:] == [("delete",), ("close",)]


def call(i):
    return {"id": f"c{i}", "type": "function", "function": {"name": "bash", "arguments": "{}"}}


TRACE = {"tools": [{"type": "function", "function": {"name": "bash", "parameters": {}}}], "messages": [
    {"role": "user", "content": "fix it"},
    *[m for i in range(6) for m in ({"role": "assistant", "content": f"step{i}", "tool_calls": [call(i)]},
                                    {"role": "tool", "tool_call_id": f"c{i}", "content": "out" * 20})],
    {"role": "assistant", "content": "done"}]}


def test_coding_traces_are_priced_where_the_renderer_keeps_them_whole(tmp_path):
    p = tmp_path / "t.jsonl"
    p.write_text(json.dumps(TRACE) + "\n")
    est = fireworks.FireworksBackend(tmp_path).estimate
    assert est(TrainSpec(base_model="glm-5p3-flash", data=p)) == 0
    assert est(TrainSpec(base_model="qwen3p6-35b-a3b", data=p)) > 0
    with pytest.raises(ValueError, match="cannot train coding agents on meta-models/Muse-Glimmer-30B"):
        est(TrainSpec(base_model="muse-glimmer-30b", data=p))


def test_a_long_trace_trains_every_turn_once_and_masked_turns_never():
    row = json.loads(json.dumps(TRACE))
    row["messages"][3]["train"] = False  # step1
    logs: list = []
    got = fireworks_worker.supervised([row], CharChat(), 500, logs.append)
    assert len(got) > 1 and all(len(t) <= 500 for t, _ in got)
    trained = "".join(chr(t) for toks, w in got for t, x in zip(toks, w) if x)
    assert [trained.count(f"step{i}") for i in range(6)] == [1, 0, 1, 1, 1, 1] and trained.count("done") == 1
    assert "nothing cut" in logs[-1]


def test_messages_keep_tool_calls_masks_and_results_names():
    from opentrain.recipes.backends.fireworks_chat import messages_for

    msgs = json.loads(json.dumps(TRACE["messages"][:4]))
    msgs[1]["train"] = False
    msgs.insert(0, {"role": "developer", "content": [{"type": "text", "text": "You code."}]})
    out = messages_for(msgs, training=True)
    assert out[0] == {"role": "system", "content": "You code.", "trainable": False}
    assert out[2]["tool_calls"][0]["function"] == {"name": "bash", "arguments": "{}"}
    assert out[3]["name"] == "bash" and [m["trainable"] for m in out] == [False, False, False, False, True]
    assert "trainable" not in messages_for(msgs)[0]
    with pytest.raises(ValueError, match="image_url"):
        messages_for([{"role": "user", "content": [{"type": "image_url"}]}])


@pytest.fixture
def server():
    """The sampler's own server and request handling, over a stand-in sampling client."""
    from opentrain.recipes.backends import fireworks_sampler as fs

    state = types.SimpleNamespace(reply="CALL", reason="stop", fail=0, connects=0, params=None, asked=0, used=[],
                                  error=RuntimeError("session expired"))

    class Client:
        def sample(self, prompt, num_samples, sampling_params):
            state.params = sampling_params
            state.asked += 1
            if state.fail:
                state.fail -= 1
                raise state.error
            return Future(types.SimpleNamespace(sequences=[types.SimpleNamespace(
                tokens=[ord(c) for c in state.reply], stop_reason=state.reason)]))

    def connect():
        state.connects += 1
        return Client()

    sdk = types.SimpleNamespace(ModelInput=types.SimpleNamespace(from_ints=list),
                                SamplingParams=sampling_params)
    srv = fs.make_server(fs.Answers(connect, CharChat(), sdk, 100, used=state.used.append), "tok")
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def post(token="tok", **body):
        req = urllib.request.Request(f"http://127.0.0.1:{srv.server_address[1]}/v1/chat/completions",
                                     json.dumps({"messages": [{"role": "user", "content": "hi"}], **body}).encode(),
                                     {"Authorization": f"Bearer {token}"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.read().decode()

    state.post = post
    yield state
    srv.shutdown()
    srv.server_close()


def test_the_sampler_answers_with_tool_calls_plain_and_streamed(server):
    r = json.loads(server.post(tools=TRACE["tools"], max_tokens=5000))
    assert r["choices"][0]["finish_reason"] == "tool_calls"
    assert r["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "bash"
    assert server.params.max_tokens == 100 - r["usage"]["prompt_tokens"] and server.params.stop == ["<end>"]
    lines = [ln[6:] for ln in server.post(stream=True).splitlines() if ln]
    assert lines[-1] == "[DONE]"
    got = [json.loads(ln) for ln in lines[:-1]]
    assert got[0]["choices"][0]["delta"]["tool_calls"][0]["index"] == 0
    assert got[1]["choices"][0]["finish_reason"] == "tool_calls" and got[2]["usage"]["completion_tokens"] == 4
    server.reply, server.reason = "half an ans", "length"
    assert json.loads(server.post())["choices"][0]["finish_reason"] == "length"


def test_the_sampler_reconnects_once_and_says_what_went_wrong(server):
    server.fail = 1
    assert json.loads(server.post())["choices"] and server.connects == 2
    for kw, code, text in (({"token": "no"}, 401, "token"), ({"messages": [{"role": "user", "content": "x" * 200}]},
                                                              400, "maximum context length is 100")):
        with pytest.raises(urllib.error.HTTPError) as e:
            server.post(**kw)
        assert e.value.code == code and text in e.value.read().decode()
    server.fail = 2
    with pytest.raises(urllib.error.HTTPError) as e:
        server.post()
    assert e.value.code == 502 and "session expired" in e.value.read().decode()


@pytest.mark.parametrize("name, fields, code", [
    ("SamplingRequestError", {"final_status": 402}, 402),  # no credit: the same on any session
    ("SamplingRequestError", {"final_status": 400}, 502),
    ("DeploymentSamplerTimeoutError", {"final_status": None, "final_error_kind": "ReadTimeout"}, 502),  # maybe billed
])
def test_a_refusal_or_a_timeout_is_not_asked_again_on_a_new_session(server, name, fields, code):
    server.error = type(name, (RuntimeError,), fields)("no")
    server.fail = 1
    with pytest.raises(urllib.error.HTTPError) as e:
        server.post()
    assert e.value.code == code and server.asked == 1 and server.connects == 1 and not server.used


def test_the_sampler_counts_every_answer_it_gave(server):
    one = json.loads(server.post())["usage"]
    server.post(stream=True)
    assert server.used[-1] == {k: 2 * one[k] for k in ("prompt_tokens", "completion_tokens")}


@pytest.fixture
def fake_sampler(tmp_path, monkeypatch):
    """The parent side, against a stand-in process that speaks the sampler's ready line and HTTP."""
    mod = tmp_path / "pkg" / "fake_sampler.py"
    mod.parent.mkdir()
    mod.write_text(textwrap.dedent('''
        import json, os, sys, threading
        from http.server import BaseHTTPRequestHandler, HTTPServer
        n = [0]
        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                ok = self.headers["Authorization"] == "Bearer " + os.environ["OPENTRAIN_FIREWORKS_SAMPLER_TOKEN"]
                data = json.dumps({"choices": [{"message": {"content": "billing"}}],
                                   "usage": {"prompt_tokens": 40, "completion_tokens": 2}}).encode()
                n[0] += 1
                print(json.dumps({"usage": {"prompt_tokens": 40 * n[0], "completion_tokens": 2 * n[0]}}), flush=True)
                self.send_response(200 if ok else 401); self.send_header("Content-Length", str(len(data)))
                self.end_headers(); self.wfile.write(data)
        s = HTTPServer(("127.0.0.1", 0), H)
        print(json.dumps({"ready": True, "port": s.server_address[1]}), flush=True)
        threading.Thread(target=lambda: (sys.stdin.read(), s.shutdown()), daemon=True).start()
        s.serve_forever()
    '''))
    monkeypatch.setattr(fireworks, "SAMPLER", "fake_sampler")
    monkeypatch.setattr(fireworks, "runner", lambda: ([sys.executable], {"PYTHONPATH": str(mod.parent)}))
    monkeypatch.setattr(fireworks, "_samplers", {})
    monkeypatch.setenv(fireworks.TOKEN_ENV, "t0k")
    yield
    for s in fireworks._samplers.values():
        s.close()


def test_text_answers_are_priced_by_prompt_and_answer(fake_sampler):
    text, p, c, cost = fireworks.sample("fireworks-sampler://acct/run-1/ot-x", "qwen3p6-35b-a3b",
                                        [{"role": "user", "content": "hi"}])
    assert (text, p, c) == ("billing", 40, 2) and cost == round((40 * 0.45 + 2 * 1.335) / 1e6, 6)


def test_a_fireworks_version_and_its_base_attempt_coding_tasks(fake_sampler, tmp_path):
    from opentrain.evals.runners import specialist_runner
    from opentrain.evals.sample import container_url, unreachable

    v = types.SimpleNamespace(checkpoint="fireworks-sampler://acct/run-1/ot-x", base_model="zai-org/GLM-5.3-Flash",
                              backend="fireworks", model_name="opentrain/v1", system_prompt=None, version="v1")
    r = specialist_runner(v)
    assert r.endpoint.model == "zai-org/GLM-5.3-Flash" and r.endpoint.api_key_env == fireworks.TOKEN_ENV
    assert r.complete([{"role": "user", "content": "hi"}], 10)["choices"]
    assert (r.usd_per_mtok_in, r.usd_per_mtok_out) == (2.96, 7.41)  # billed also after a free run
    base = fireworks.endpoint("zai-org/GLM-5.3-Flash")
    assert base.base_url != r.endpoint.base_url and base.model == r.endpoint.model
    assert "host.docker.internal" in container_url(base.base_url, "docker")
    assert "run the attempts in docker" in unreachable(base.base_url, "modal")
    assert not unreachable(base.base_url, "docker") and not unreachable("https://x.modal.run/v1", "modal")


def test_scoring_the_base_records_what_fireworks_bills(fake_sampler, tmp_path):
    """The base and the trained version cost the same per token, whoever counts: the runner here, or the sampler for
    an agent in a container, which reports no cost."""
    import time

    from opentrain.evals.runtime import DirectRunner
    from opentrain.kernel.spend import Ledger
    from opentrain.recipes.service import RunService

    runner = DirectRunner(fireworks.endpoint("zai-org/GLM-5.3-Flash"))
    assert (runner.usd_per_mtok_in, runner.usd_per_mtok_out) == (2.96, 7.41)
    notes: list = []
    svc = RunService.__new__(RunService)
    svc.ledger = Ledger(tmp_path)
    svc.run = types.SimpleNamespace(run_id="r1", add=lambda kind, **kw: notes.append((kind, kw)))

    def ask():
        s = next(iter(fireworks._samplers.values()))
        had = s.usage["prompt_tokens"]
        runner.complete([{"role": "user", "content": "hi"}], 10)
        until = time.monotonic() + 10
        while s.usage["prompt_tokens"] == had and time.monotonic() < until:
            time.sleep(0.01)

    ask()  # before the scoring: not its cost
    with pytest.raises(KeyError), svc._serving(runner, "serving base"):
        ask()
        ask()
        raise KeyError  # work that failed was billed all the same
    usd = round(2 * (40 * 2.96 + 2 * 7.41) / 1e6, 6)
    assert svc.ledger.totals("r1")["api"]["committed"] == usd and notes == [("spend", {"usd": usd, "what": "serving base"})]
    with svc._serving(runner, "sampling here", tokens=False):  # each attempt records its own
        ask()
    assert svc.ledger.totals("r1")["api"]["committed"] == usd


def test_a_fireworks_version_is_answered_by_the_sampler(tmp_path, monkeypatch):
    from opentrain.kernel import complete as cm

    v = types.SimpleNamespace(checkpoint="fireworks-sampler://acct/run-1/ot-x", base_model="qwen3p6-35b-a3b",
                              backend="fireworks")
    monkeypatch.setattr(fireworks, "sample", lambda ck, base, msgs, **kw: ("<think>\n</think>\n\nbug", 30, 3, 0.0001))
    c = cm._fireworks(v, [{"role": "user", "content": "x"}], 16, 30, 0.0)
    assert c.text == "bug" and c.cost == 0.0001 and c.output_tokens == 3


def test_rl_samples_grades_and_trains_with_importance_sampling(sdk, data, tmp_path, monkeypatch):
    """GRPO on the Training API: a snapshot per step, samples graded here, advantages around the group
    mean, the sampler's logprobs as the anchor, one optimizer step per batch."""
    mod = sys.modules["fireworks.training.sdk"]

    answers = iter(["billing", "bug"] * 1000)

    class Sampler:
        def sample(self, prompt, num_samples, sampling_params):
            seqs = [types.SimpleNamespace(tokens=[ord(c) for c in next(answers)], logprobs=None)
                    for _ in range(num_samples)]
            return Future(types.SimpleNamespace(sequences=[
                types.SimpleNamespace(tokens=q.tokens, logprobs=[-0.5] * len(q.tokens)) for q in seqs]))

    service = mod.FiretitanServiceClient
    service.create_sampling_client = lambda self, model_path, base_model: sdk.append(("sampler", model_path)) or Sampler()
    training_cls = type(service("k", "u").create_lora_training_client("b", 8))
    training_cls.optim_step = lambda self, adam, grad_accumulation_normalization=None: (
        sdk.append(("opt", adam.learning_rate, grad_accumulation_normalization)) or Future(None))
    mod.SamplingParams = sampling_params
    mod.GradAccNormalization = types.SimpleNamespace(NUM_LOSS_TOKENS="num_loss_tokens")
    store = JobStore(tmp_path)
    spec = TrainSpec(base_model="qwen3p6-35b-a3b", data=data, method="rl", lora_rank=8, learning_rate=4e-5,
                     extra={"steps": 2, "prompts_per_step": 2, "samples": 2, "max_new_tokens": 8,
                            "grader": {"type": "exact"}})
    job = new_job(store, spec)
    fireworks_worker.run(store, store.load(job["job_id"]))
    j = store.load(job["job_id"])
    assert j["state"] == "succeeded" and j["checkpoint"].startswith("fireworks-sampler://")
    fb = [c for c in sdk if c[0] == "fb"]
    assert fb and all(c[2] == "importance_sampling" for c in fb)
    assert ("opt", 4e-5, "num_loss_tokens") in sdk
    assert sum(1 for c in sdk if c[0] == "sampler") == 2  # a fresh snapshot per step
    assert 0 <= j["reward"] <= 1 and j["cost_usd"] > 0 and sdk[-2:] == [("delete",), ("close",)]


def test_rejection_trains_the_kept_answers_with_their_stop_token(sdk, data, tmp_path):
    mod = sys.modules["fireworks.training.sdk"]
    trained = []

    class Sampler:
        def sample(self, prompt, num_samples, sampling_params):
            return Future(types.SimpleNamespace(sequences=[  # "bug" comes without its stop token, "billing" with it
                types.SimpleNamespace(tokens=[ord(c) for c in "bug"], logprobs=None),
                types.SimpleNamespace(tokens=[*(ord(c) for c in "billing"), 0], logprobs=None)]))

    service = mod.FiretitanServiceClient
    service.create_sampling_client = lambda self, model_path, base_model: Sampler()
    type(service("k", "u").create_lora_training_client("b", 8)).forward_backward = lambda self, batch, loss: (
        trained.extend(d.loss_fn_inputs["target_tokens"] for d in batch)
        or Future(types.SimpleNamespace(metrics={"loss:sum": 0.5})))
    mod.SamplingParams = sampling_params
    mod.GradAccNormalization = types.SimpleNamespace(NUM_LOSS_TOKENS="num_loss_tokens")
    store = JobStore(tmp_path)
    job = new_job(store, TrainSpec(base_model="qwen3p6-35b-a3b", data=data, method="rejection", lora_rank=8,
                                   extra={"rounds": 1, "samples": 2, "keep": 1, "max_new_tokens": 20,
                                          "grader": {"type": "exact"}}))
    fireworks_worker.run(store, store.load(job["job_id"]))
    assert store.load(job["job_id"])["state"] == "succeeded", store.logs(job["job_id"])
    assert len(trained) == 5 and all(t[-1] == 0 and t[-2] != 0 for t in trained)


def test_opd_is_refused_on_fireworks(data):
    with pytest.raises(ValueError, match="opd runs on: modal, runpod"):
        fireworks.FireworksBackend.estimate(None, TrainSpec(base_model="qwen3p6-35b-a3b", data=data, method="opd"))


def test_a_fireworks_key_is_enough_to_run_the_agent(monkeypatch):
    """The same key the trainer uses also runs chats: tool-calling models, no CLI login."""
    from opentrain.kernel import config
    from opentrain.kernel import engines as providers
    from opentrain.kernel.engines import agents

    monkeypatch.setattr(config, "load_global", lambda: {})
    monkeypatch.setattr(providers, "_credential", lambda pid: ("fw-test-key", "connected") if pid == "fireworks" else (None, ""))
    monkeypatch.setattr(agents, "AGENTS", {})
    refs = [m.ref for m in providers.CATALOGUE if m.provider == "fireworks"]
    assert providers.FIREWORKS_AGENT in refs
    assert "kimi-k3" in "".join(refs)
    assert providers.default_model() == providers.FIREWORKS_AGENT
    provider, model = parse_ref(providers.FIREWORKS_AGENT)
    assert provider == "fireworks" and model.startswith("accounts/fireworks/models/")
    got = providers.get(providers.FIREWORKS_AGENT)
    assert got.id == "fireworks" and got.api_key == "fw-test-key"
    assert got.base_url == "https://api.fireworks.ai/inference/v1"


# ---------------------------------------------------------------- keeping and downloading the weights

SESSION = "accounts/me/trainingSessions/ts-1"


def trained(state, sdk, data, monkeypatch, fail=False):
    """A finished run and its version; ``fail``: Fireworks refused to promote it."""
    from opentrain.evals.registry import Registry

    if fail:
        monkeypatch.setattr(fireworks_worker, "promote", lambda *a: (_ for _ in ()).throw(RuntimeError("HTTP 503")))
    store = JobStore(state)
    job = new_job(store, TrainSpec(base_model="glm-5p3-flash", data=data, epochs=1), "glm-5p3-flash", "free")
    fireworks_worker.run(store, store.load(job["job_id"]))
    job = store.load(job["job_id"])
    assert job["state"] == "succeeded"
    v = Registry(state).add(run_id=None, base_model="zai-org/GLM-5.3-Flash", backend="fireworks",
                            checkpoint=job["checkpoint"], serving={})
    return store, job, v


def tensors(*names):
    head = json.dumps({n: {} for n in names}).encode()
    return len(head).to_bytes(8, "little") + head


def fake_firectl(tmp_path, monkeypatch, body):
    """A ``firectl`` on PATH; ``$4`` is the folder it downloads to. What the real one says unsigned is copied here."""
    d = tmp_path / "bin"
    d.mkdir()
    (d / "firectl").write_text('#!/bin/sh\n[ -n "$FIREWORKS_API_KEY" ] && exit 9\n' + body)
    (d / "firectl").chmod(0o755)
    monkeypatch.setenv("PATH", str(d), prepend=":")


def test_a_snapshot_that_was_not_promoted_is_promoted_when_exported(tmp_path, data, sdk, monkeypatch):
    from opentrain.data.export import export_weights
    from opentrain.serve import local

    store, job, v = trained(tmp_path, sdk, data, monkeypatch, fail=True)
    assert "fireworks_output_model" not in job and job["fireworks_session"] == SESSION
    snap, asked = job["fireworks_snapshot"], []

    def api(path, body=None, timeout=0):
        asked.append((path, body))
        row = lambda n, at, ok=True: {"name": f"{SESSION}/checkpoints/run-1-{n}-ab", "promotable": ok,  # noqa: E731
                                      "createTime": at}
        return {"model": {}} if body else {
            "trainingSessionCheckpoints": [row(snap, "1"), row(snap, "0", False), row("s1-other", "2")]}

    monkeypatch.setattr(fireworks, "_api", api)
    (tmp_path / "w").write_bytes(tensors("layers.3.moe.experts.w1.lora_A.weight"))
    fake_firectl(tmp_path, monkeypatch, f'mkdir "$4/m" && echo {{}} > "$4/m/adapter_config.json" && '
                                        f'cp {tmp_path / "w"} "$4/m/adapter_model.safetensors"\n')
    out = export_weights(tmp_path, v.version, tmp_path / "out")
    model = store.load(job["job_id"])["fireworks_output_model"]
    assert model.startswith("accounts/me/models/opentrain-") and len(model.rsplit("/", 1)[-1]) <= 63
    assert asked[1] == (f"{SESSION}/checkpoints/run-1-{snap}-ab:promote",
                        {"output_model": model, "base_model": "accounts/fireworks/models/glm-5p3-flash"})
    assert out["files"] == ["adapter_config.json", "adapter_model.safetensors", "opentrain.json"]
    assert out["layout"] == "shared-outer" and "PeftModel" not in out["load"]
    with pytest.raises(local.LocalError, match="shared-outer"):  # PEFT would drop the experts silently
        local.merged(tmp_path, v.version)


def test_a_promote_whose_answer_was_lost_counts_as_kept(monkeypatch):
    row = {"name": f"{SESSION}/checkpoints/run-1-ot-1-ab", "promotable": True, "createTime": "1"}
    exists = [True]

    def api(path, body=None, timeout=0):
        if body:
            raise fireworks.FireworksError("HTTP 409: already exists")
        if "/models/" in path and not exists[0]:
            raise fireworks.FireworksError("HTTP 404")
        return {"trainingSessionCheckpoints": [row]}

    monkeypatch.setattr(fireworks, "_api", api)
    assert fireworks.promote("fireworks-1", SESSION, "ot-1", "glm-5p3-flash").endswith("/models/opentrain-1")
    exists[0] = False
    with pytest.raises(fireworks.FireworksError, match="409"):
        fireworks.promote("fireworks-1", SESSION, "ot-1", "glm-5p3-flash")


def test_a_refused_download_says_what_to_do(tmp_path, data, sdk, monkeypatch):
    from opentrain.data.export import export_weights

    _, _, v = trained(tmp_path, sdk, data, monkeypatch)
    fake_firectl(tmp_path, monkeypatch, "echo 'Failed to execute: error getting model download endpoint: error getting "
                                        "ID token: not signed in, run `firectl signin` first' >&2; exit 1\n")
    with pytest.raises(ValueError, match="accounts/me/models/kept: .*not signed in.*firectl signin"):
        export_weights(tmp_path, v.version, tmp_path / "out")
    (tmp_path / "bin" / "firectl").write_text(  # what a signed-in account without download access gets
        "#!/bin/sh\necho 'rpc error: code = FailedPrecondition desc = model downloading is restricted, please contact "
        "Fireworks AI to get access' >&2; exit 1\n")
    with pytest.raises(ValueError, match="accounts/me/models/kept: .*restricted.*support@fireworks.ai"):
        export_weights(tmp_path, v.version, tmp_path / "out")
    monkeypatch.setattr(fireworks.shutil, "which", lambda name: None)
    with pytest.raises(ValueError, match="kept on Fireworks.*install firectl"):
        export_weights(tmp_path, v.version, tmp_path / "out")


def test_a_passing_server_error_is_tried_again_and_a_refusal_is_not(monkeypatch):
    import io

    answers, waits = [502, 503, None, 403], []

    def urlopen(req, timeout):
        code = answers.pop(0)
        if code:
            raise urllib.error.HTTPError(req.full_url, code, "", {}, io.BytesIO(b"<html>"))
        return io.BytesIO(b'{"model": {}}')

    monkeypatch.setenv("FIREWORKS_API_KEY", "fw-test")
    monkeypatch.setattr(fireworks.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(fireworks.time, "sleep", waits.append)
    assert fireworks._api("x:promote", {}) == {"model": {}} and waits == [10, 30]
    with pytest.raises(fireworks.FireworksError, match="HTTP 403"):
        fireworks._api("x")
    assert not answers and len(waits) == 2
