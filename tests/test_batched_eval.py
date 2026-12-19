"""Dataset evals: open models on Modal answer every row in one batch, an eval never hangs on a server that
stopped answering, and weights made outside OpenTrain can be registered and evaluated.

2026-12-09 bench: the built-in eval of 349 rows took 37 min against 6.5 min for a hand-written offline vLLM
script, and a GLM eval sat at 12/95 rows for 79 min before it was lost. No test here calls Modal, Hugging Face
or a model: the Modal function and the Hub are faked."""

from __future__ import annotations

import json
import threading
import time
import types
from pathlib import Path

import pytest

from opentrain.data import datasets as dsm
from opentrain.evals import datasets as evals
from opentrain.evals import registry as regm
from opentrain.evals.registry import Registry
from opentrain.kernel import complete as cm
from opentrain.kernel.progress import Cancelled
from opentrain.kernel.spend import Ledger, Meter
from opentrain.recipes.backends import batch_gen
from opentrain.recipes.backends import modal_backend as mb


def _data(state: Path, n: int = 20, system: str | None = None, **meta) -> list[dict]:
    ds = dsm.Datasets(state)
    ds.add("d", [{"prompt": f"say {i}", "completion": f"ref-{i}"} for i in range(n)], heldout=1.0,
           **({"system": system} if system else {}))
    ds.update_meta("d", grader={"type": "exact"}, **meta)
    return ds.heldout_rows("d")


class FakeModal:
    """``modal_backend.batch_generate`` as the Modal function would run it: answers each prompt with its own
    reference for even rows (so grading here has something to check), records what it was sent."""

    def __init__(self, monkeypatch, *, script=None):
        self.spec, self.convs, self.stopped = None, None, []
        self.release = threading.Event()
        self.script = script
        monkeypatch.setattr(mb, "batch_generate", self.generate)
        monkeypatch.setattr(mb, "stop_app", self.stop)

    def stop(self, app_id):
        self.stopped.append(app_id)
        self.release.set()
        return True, f"Modal app {app_id} stopped"

    def generate(self, spec, convs, *, timeout_s):
        self.spec, self.convs, self.timeout_s = spec, convs, timeout_s
        yield {"event": "app", "app_id": "ap-1", "gpus": ["L4"]}
        yield {"event": "started", "gpu": "NVIDIA L4", "versions": {"vllm": "0.34.0"}}
        if self.script:
            yield from self.script(self)
            return
        yield {"event": "loaded", "seconds": 30}
        for start, end in batch_gen.parts(len(convs), spec["chunk"]):
            yield {"event": "rows", "start": start, "seconds": 2.0,
                   "answers": [{"text": self.answer(c), "input_tokens": 9, "output_tokens": 3}
                               for c in convs[start:end]]}
        yield {"event": "done", "seconds": 40}

    @staticmethod
    def answer(conv):
        n = int(conv[-1]["content"].split()[-1])
        return f"<think>hmm</think>ref-{n}" if n % 2 == 0 else "wrong"


# ---------------------------------------------------------------------- one batch on Modal


def test_an_open_model_on_modal_is_answered_in_one_batch_and_graded_here(tmp_path, monkeypatch):
    rows = _data(tmp_path, 20, system="Answer tersely.")
    fake = FakeModal(monkeypatch)
    monkeypatch.setattr(evals, "complete", lambda *a, **k: pytest.fail("no row may go to a server one by one"))
    seen = []
    rec = evals.run(tmp_path, tmp_path, "d", "modal/Qwen/Qwen3-4B-Instruct-2507", progress=lambda d, n: seen.append(d))
    assert fake.spec["base"] == "Qwen/Qwen3-4B-Instruct-2507" and fake.spec["adapter"] is None
    assert fake.spec["max_tokens"] == 2048 and fake.spec["max_model_len"] >= 2048
    # only prompts went to Modal, with the dataset's system prompt; never a reference
    assert len(fake.convs) == len(rows) and all(c[0] == {"role": "system", "content": "Answer tersely."}
                                                 for c in fake.convs)
    assert "ref-" not in json.dumps(fake.convs)
    s = rec["summary"]
    assert s["rows"] == s["graded"] == 20 and s["passed"] == 10  # graded here, the think block stripped first
    assert rec["answered"] == "one batch on Modal" and sorted(seen) == list(range(1, 21))
    assert all("answer" not in r for r in rec["rows"])  # held-out answers stay sealed
    assert evals.answers(tmp_path, rec["id"], sealed_ok=True)[0]["answer"].startswith(("ref-", "wrong"))


def test_a_batched_eval_counts_the_gpu_and_charges_what_it_ran(tmp_path, monkeypatch):
    _data(tmp_path, 6)
    FakeModal(monkeypatch)
    led = Ledger(tmp_path)
    rec = evals.run(tmp_path, tmp_path, "d", "modal/org/model-4B", meter=Meter(led, "eval"))
    assert led.reserved() == 0 and rec["summary"]["cost_usd"] == pytest.approx(led.committed(), abs=1e-3)
    assert rec["summary"]["rows"] == 6  # money never stops an eval part-way


def test_a_batched_eval_starts_on_the_chats_serve_gpu_and_is_priced_there(tmp_path, monkeypatch):
    from opentrain.kernel.tools.data import usd_estimate

    _data(tmp_path, 6)
    fake = FakeModal(monkeypatch)
    evals.run(tmp_path, tmp_path, "d", "modal/org/model-4B")
    assert "gpus" not in fake.spec  # no choice: Modal tries the GPUs that hold it, fastest first
    evals.run(tmp_path, tmp_path, "d", "modal/org/model-4B", serve_gpus=["H100"])
    assert fake.spec["gpus"] == ["H100"]
    default = mb.eval_options("org/model-4B", 6, 2048)[0]["gpu"]
    other = next(g for g in ("H100", "L4") if g != default)
    assert usd_estimate(tmp_path, "modal/org/model-4B", 6, gpus=[other]) == \
        mb.eval_estimate("org/model-4B", 6, 2048, [other]) != mb.eval_estimate("org/model-4B", 6, 2048)


def test_versions_on_modal_send_their_adapter_prompt_and_the_thinking_switch(tmp_path, monkeypatch):
    _data(tmp_path, 4, inference={"thinking": True, "max_tokens": 4096})
    fake = FakeModal(monkeypatch)
    reg = Registry(tmp_path)
    v1 = reg.add(run_id="r", base_model="Qwen/Qwen3-8B", backend="modal", checkpoint="modal://job-1",
                 serving={"lora_rank": 48})
    v2 = reg.add_prompt(v1.version, "Be careful.", base_model="Qwen/Qwen3-8B")
    evals.run(tmp_path, tmp_path, "d", v2.version)
    assert fake.spec["adapter"] == {"path": "/vol/adapters/job-1", "rank": 48}
    assert fake.spec["max_tokens"] == 4096 and fake.spec["chat_template_kwargs"] == {"enable_thinking": True}
    assert fake.convs[0][0]["content"].startswith("Be careful.")
    # a version served from an address someone set, or an API model, is not batched
    v3 = reg.add(run_id=None, base_model="b", backend="local", checkpoint="x", serving={"base_url": "http://h/v1"})
    assert cm.batch_target(v3.version, tmp_path) is None and cm.batch_target("anthropic/claude-x") is None
    with pytest.raises(dsm.DatasetError, match="one batch"):
        evals.run(tmp_path, tmp_path, "d", "anthropic/claude-x", batched=True)


@pytest.mark.parametrize("event", [{"event": "error", "error": "CUDA out of memory", "trace": "Traceback..."}, None])
def test_a_batch_that_fails_or_ends_early_fails_the_eval_and_saves_nothing(tmp_path, monkeypatch, event):
    _data(tmp_path, 6)

    def script(fake):
        yield {"event": "loaded", "seconds": 1}
        yield {"event": "rows", "start": 0, "answers": [{"text": "ref-0"}], "seconds": 1}
        if event:
            yield event

    fake = FakeModal(monkeypatch, script=script)
    with pytest.raises(cm.CompletionError, match="1/6 rows answered"):
        evals.run(tmp_path, tmp_path, "d", "modal/org/m")
    assert evals.list_evals(tmp_path) == [] and fake.stopped == ["ap-1"]


def test_a_batch_that_stops_answering_is_stopped_and_its_gpu_released(tmp_path, monkeypatch):
    _data(tmp_path, 6)
    monkeypatch.setenv("OPENTRAIN_EVAL_STALL", "0.3")
    monkeypatch.setattr(evals, "WATCH_SECONDS", 0.05)

    def script(fake):
        yield {"event": "loaded", "seconds": 1}
        fake.release.wait(30)  # vLLM hangs; only stopping the app ends it
        raise RuntimeError("app stopped")

    fake = FakeModal(monkeypatch, script=script)
    t0 = time.time()
    with pytest.raises(cm.CompletionError, match="stopped answering at 0/6 rows"):
        evals.run(tmp_path, tmp_path, "d", "modal/org/m")
    assert time.time() - t0 < 5 and fake.stopped == ["ap-1"]


def test_cancelling_a_batched_eval_stops_the_modal_app_at_once(tmp_path, monkeypatch):
    _data(tmp_path, 6)
    monkeypatch.setattr(evals, "WATCH_SECONDS", 0.05)
    flag = threading.Event()

    def script(fake):
        yield {"event": "loaded", "seconds": 1}
        flag.set()
        fake.release.wait(30)
        raise RuntimeError("app stopped")

    fake = FakeModal(monkeypatch, script=script)
    with pytest.raises(Cancelled):
        evals.run(tmp_path, tmp_path, "d", "modal/org/m", cancelled=flag.is_set)
    assert fake.stopped == ["ap-1"]


def test_the_modal_function_loads_the_model_once_and_answers_in_parts():
    calls = []

    class LLM:
        def __init__(self, **kw):
            calls.append(("load", kw))

        def chat(self, convs, sp, **kw):
            calls.append(("chat", len(convs), sp, kw))
            return [types.SimpleNamespace(prompt_token_ids=[1, 2], outputs=[types.SimpleNamespace(
                text=c[-1]["content"].upper(), token_ids=[1, 2, 3], finish_reason="stop")]) for c in convs]

    fake_vllm = types.SimpleNamespace(LLM=LLM, SamplingParams=lambda **kw: kw,
                                      LoRARequest=lambda name, n, path: ("lora", path))
    spec = {"base": "Qwen/Qwen3-8B", "adapter": {"hf": "me/my-lora", "rank": 24}, "max_tokens": 64,
            "max_model_len": 32768, "chat_template_kwargs": {"enable_thinking": False}, "chunk": 2}
    convs = [[{"role": "user", "content": f"q{i}"}] for i in range(5)]
    evs = list(batch_gen.run(spec, convs, vllm=fake_vllm, download=lambda repo: f"/cache/{repo}"))
    assert [e["event"] for e in evs] == ["loaded", "rows", "rows", "rows", "done"]
    assert [a["text"] for e in evs if e["event"] == "rows" for a in e["answers"]] == [f"Q{i}" for i in range(5)]
    load = [c for c in calls if c[0] == "load"]
    assert len(load) == 1 and load[0][1]["enable_lora"] and load[0][1]["max_lora_rank"] == 32
    assert load[0][1]["generation_config"] == "vllm" and load[0][1]["max_model_len"] == 32768
    _, n, sp, kw = calls[1]
    assert sp == {"temperature": 0.0, "max_tokens": 64} and kw["lora_request"] == ("lora", "/cache/me/my-lora")
    assert kw["chat_template_kwargs"] == {"enable_thinking": False}
    bad = list(batch_gen.run({**spec, "adapter": None}, convs, vllm=types.SimpleNamespace(
        LLM=lambda **kw: (_ for _ in ()).throw(RuntimeError("OOM")), SamplingParams=dict, LoRARequest=None)))
    assert bad[-1]["event"] == "error" and "OOM" in bad[-1]["error"]


def test_the_modal_eval_function_runs_on_the_pinned_vllm_with_the_safe_env():
    app = (Path(mb.__file__).with_name("opentrain_modal.py")).read_text()
    block = app[app.index('if MODE == "eval":'):]
    assert "SERVE_PACKAGES" in block and "SAFE_ENV" in block and "batch_gen.py" in block
    assert 'MODE in ("train", "serve", "eval")' in app  # refuses to start without OT_VLLM


# ---------------------------------------------------------------------- never hang


class Blocked:
    """A ``complete`` whose requests never come back until released (a hung server)."""

    def __init__(self, monkeypatch):
        self.calls, self.gate = 0, threading.Event()
        monkeypatch.setattr(evals, "complete", self)

    def __call__(self, *a, **k):
        self.calls += 1
        assert k.get("probe") is False  # the job checked the server once; rows do not wait on it again
        self.gate.wait(30)
        raise cm.CompletionError("released")


@pytest.fixture
def fast(monkeypatch):
    monkeypatch.setattr(evals, "WATCH_SECONDS", 0.05)
    yield


def test_a_server_that_stops_answering_fails_the_eval_at_k_of_n(tmp_path, monkeypatch, fast):
    _data(tmp_path, 30)
    monkeypatch.setenv("OPENTRAIN_EVAL_STALL", "0.3")
    hung = Blocked(monkeypatch)
    t0 = time.time()
    with pytest.raises(cm.CompletionError, match="stopped answering at 0/30 rows"):
        evals.run(tmp_path, tmp_path, "d", "openai/gpt-x")
    hung.gate.set()
    assert time.time() - t0 < 5 and evals.list_evals(tmp_path) == []


def test_an_eval_has_a_deadline_for_the_whole_job(tmp_path, monkeypatch, fast):
    _data(tmp_path, 5)
    monkeypatch.setenv("OPENTRAIN_EVAL_DEADLINE", "0.3")
    hung = Blocked(monkeypatch)
    with pytest.raises(cm.CompletionError, match="past its deadline"):
        evals.run(tmp_path, tmp_path, "d", "openai/gpt-x")
    hung.gate.set()
    monkeypatch.delenv("OPENTRAIN_EVAL_DEADLINE")
    assert evals.deadline_seconds(349, 32, 2048) == evals.READY_SECONDS + 11 * evals.ROW_SECONDS


def test_cancel_does_not_wait_for_rows_in_flight(tmp_path, monkeypatch, fast):
    _data(tmp_path, 5)
    hung = Blocked(monkeypatch)
    t0 = time.time()
    with pytest.raises(Cancelled):
        evals.run(tmp_path, tmp_path, "d", "openai/gpt-x", cancelled=lambda: time.time() - t0 > 0.2)
    hung.gate.set()
    assert time.time() - t0 < 3


def test_requests_that_time_out_in_a_row_mark_the_server_down(tmp_path, monkeypatch, fast):
    _data(tmp_path, 60)
    calls = []

    def timeout(*a, **k):
        calls.append(1)
        raise cm.Timeout("openai/gpt-x did not answer within 300s")

    monkeypatch.setattr(evals, "complete", timeout)
    monkeypatch.setenv("OPENTRAIN_EVAL_CONCURRENCY", "2")
    with pytest.raises(cm.CompletionError, match="stopped answering: 3 requests in a row"):
        evals.run(tmp_path, tmp_path, "d", "openai/gpt-x")
    assert len(calls) < 10


def test_a_request_that_times_out_says_so(tmp_path, monkeypatch):
    v = Registry(tmp_path).add(run_id=None, base_model="b", backend="local", checkpoint="x",
                               serving={"base_url": "http://127.0.0.1:9/v1", "model": "m"})

    def urlopen(*a, **k):
        raise TimeoutError("timed out")

    monkeypatch.setattr(cm.urllib.request, "urlopen", urlopen)
    with pytest.raises(cm.Timeout, match="did not answer within 5s"):
        cm.complete(v.version, [{"role": "user", "content": "hi"}], state=tmp_path, timeout=5)


def test_the_server_is_checked_once_per_eval_not_once_per_row(tmp_path, monkeypatch):
    _data(tmp_path, 12)
    probes, asked = [], []
    monkeypatch.setattr(evals, "prepare", lambda target, state: probes.append(target))

    def answer(target, messages, **k):
        asked.append(k["probe"])
        return cm.Completion("ref-0", 0.1)

    monkeypatch.setattr(evals, "complete", answer)
    evals.run(tmp_path, tmp_path, "d", "runpod/org/m")  # RunPod: requests, not a batch
    assert probes == ["runpod/org/m"] and asked == [False] * 12


def test_concurrency_follows_who_answers_and_can_be_set(tmp_path, monkeypatch):
    assert evals.concurrency("claude-code/haiku") == 4
    assert evals.concurrency("anthropic/claude-x") == 8
    assert evals.concurrency("modal/org/m") == 32 > evals.concurrency("fireworks/x") > 8
    v = Registry(tmp_path).add(run_id=None, base_model="b", backend="runpod", checkpoint="runpod://j")
    assert evals.concurrency(v.version, tmp_path) == 32
    monkeypatch.setenv("OPENTRAIN_EVAL_CONCURRENCY", "3")
    assert evals.concurrency("modal/org/m") == 3


# ---------------------------------------------------------------------- weights made outside OpenTrain


@pytest.fixture
def hub(monkeypatch):
    repos = {
        "me/qwen-lora": {"files": ["adapter_config.json", "adapter_model.safetensors"],
                         "adapter": {"base_model_name_or_path": "Qwen/Qwen3-8B", "r": 16}},
        "me/qwen-merged": {"files": ["config.json", "model.safetensors"]},
        "me/odd-lora": {"files": ["adapter_config.json"], "adapter": {"base_model_name_or_path": "/tmp/base", "r": 8}},
        "me/empty": {"files": ["README.md"]},
    }

    def get(url):
        if "/api/models/" in url:
            repo = url.split("/api/models/")[1]
            if repo not in repos:
                raise regm.RegistryError(f"{repo}: 404")
            return {"sha": "abc123", "siblings": [{"rfilename": f} for f in repos[repo]["files"]]}
        repo = url.removeprefix(regm.HF + "/").split("/resolve/")[0]
        return repos[repo]["adapter"]

    monkeypatch.setattr(regm, "_hf_json", get)
    vol = {"adapters/run7/adapter_config.json": json.dumps({"base_model_name_or_path": "Qwen/Qwen3-4B", "r": 64}),
           "exp/a/b/adapter_config.json": json.dumps({"base_model_name_or_path": "Qwen/Qwen3-4B", "r": 8})}
    monkeypatch.setattr(regm, "_volume_file", lambda p: vol.get(p, None) and vol[p].encode())
    return repos


def test_outside_weights_are_checked_and_resolved(hub):
    a = regm.resolve_outside("https://huggingface.co/me/qwen-lora")
    assert (a["checkpoint"], a["base_model"], a["rank"]) == ("hf-lora://me/qwen-lora", "Qwen/Qwen3-8B", 16)
    assert a["origin"]["revision"] == "abc123" and a["origin"]["kind"] == "adapter"
    m = regm.resolve_outside("me/qwen-merged", base_model="Qwen/Qwen3-8B")
    assert (m["checkpoint"], m["base_model"], m["origin"]["merged_from"]) == ("hf://me/qwen-merged", "me/qwen-merged",
                                                                             "Qwen/Qwen3-8B")
    assert regm.resolve_outside("/vol/adapters/run7")["checkpoint"] == "modal://run7"
    assert regm.resolve_outside("modal-volume://exp/a/b")["checkpoint"] == "modal-volume://exp/a/b"
    for source, kw, msg in [("me/qwen-lora", {"base_model": "Qwen/Qwen3-4B"}, "trained on Qwen/Qwen3-8B"),
                            ("me/odd-lora", {}, "which base model"), ("me/empty", {}, "neither config.json"),
                            ("me/qwen-merged", {"kind": "adapter"}, "not a LoRA adapter"),
                            ("/vol/adapters/nothing", {}, "no LoRA adapter at adapters/nothing"),
                            ("./local/dir", {}, "neither a Hugging Face repo"), ("me/missing", {}, "404")]:
        with pytest.raises(regm.RegistryError, match=msg):
            regm.resolve_outside(source, **kw)
    assert regm.resolve_outside("me/odd-lora", base_model="Qwen/Qwen3-1.7B")["base_model"] == "Qwen/Qwen3-1.7B"


def test_a_registered_adapter_is_evaluated_and_gated_like_any_version(tmp_path, monkeypatch, hub):
    _data(tmp_path, 10)
    reg = Registry(tmp_path)
    v = reg.add_outside(regm.resolve_outside("me/qwen-lora"), dataset="d")
    cm.check_target(v.version, tmp_path)  # a version: accepted
    with pytest.raises(cm.CompletionError, match="ship register"):
        cm.check_target("/vol/adapters/run7", tmp_path)
    assert cm.batch_target(v.version, tmp_path) == {"base": "Qwen/Qwen3-8B", "prompts": [],
                                                    "adapter": {"hf": "me/qwen-lora", "rank": 16}}
    fake = FakeModal(monkeypatch)
    evals.run(tmp_path, tmp_path, "d", "modal/Qwen/Qwen3-8B")
    fake.answer = staticmethod(lambda conv: f"ref-{conv[-1]['content'].split()[-1]}")
    evals.run(tmp_path, tmp_path, "d", v.version)
    assert fake.spec["adapter"] == {"hf": "me/qwen-lora", "rank": 16}
    d = evals.decide(tmp_path, "d", v.version, "modal/Qwen/Qwen3-8B", min_rows=5)
    assert d["promote"] and d["candidate_score"] == 1.0 and d["baseline_score"] == 0.5
    from opentrain.serve.serving import ServingError, endpoint_for

    with pytest.raises(ServingError, match="registered from outside"):
        endpoint_for(reg.get(v.version))
    merged = reg.add_outside(regm.resolve_outside("me/qwen-merged"))
    asked = []
    monkeypatch.setattr(mb, "endpoint", lambda base, *a, **k: asked.append(base) or "ep")
    assert endpoint_for(merged) == "ep" and asked == ["me/qwen-merged"]
    assert cm.batch_target(merged.version, tmp_path)["base"] == "me/qwen-merged"


def test_the_register_tool_records_the_version_and_where_it_came_from(tmp_path, monkeypatch, hub):
    from opentrain.kernel.trainfile import Trainfile
    from opentrain.recipes.service import RunService, ToolError

    state = tmp_path / ".opentrain"
    _data(state, 4)
    srv = RunService(state, "trainer", None, Trainfile())
    out = srv.t_version_register("me/qwen-lora", dataset="d")
    assert out["version"] == "v1" and out["origin"]["source"] == "me/qwen-lora"
    assert Registry(state).get("v1").dataset == "d"
    assert any(e["kind"] == "checkpoint" and e["data"]["origin"]["revision"] == "abc123" for e in srv.run.events())
    with pytest.raises(ToolError, match="which base model"):
        srv.t_version_register("me/odd-lora")
    assert "not known here" in out["next"] and "data" not in out["origin"]


def test_registered_weights_keep_the_training_files_they_declare(tmp_path, monkeypatch, hub):
    from opentrain.kernel.tools.data import trained_on
    from opentrain.kernel.trainfile import Trainfile
    from opentrain.recipes.service import RunService, ToolError

    state = tmp_path / ".opentrain"
    _data(state, 4)
    f = tmp_path / "used.csv"
    f.write_text("question,answer\nsay 1,ref-1\nsay 2,ref-2\n")
    srv = RunService(state, "trainer", None, Trainfile())
    out = srv.t_version_register("me/qwen-lora", dataset="d", data=[str(f)])
    assert out["origin"]["data"]["rows"] == 2 and "2 training rows declared" in out["next"]
    frozen = trained_on(state, Registry(state).get(out["version"]))["files"]
    assert len(frozen) == 1 and "say 1" in frozen[0].read_text()
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"neither": 1, "of": 2, "them": 3}\n')
    with pytest.raises(ToolError, match="bad.jsonl, row 1"):
        srv.t_version_register("me/qwen-lora", data=[str(bad)])
