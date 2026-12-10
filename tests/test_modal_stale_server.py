"""Dec 10, After: OpenTrain redeployed the 9B server with the trained adapter, but the base-only container
from Before was still warm. It answered every readiness check ("models: base") and every check kept it warm,
so the deployment with v1 never started; the wait ran 25 minutes and its error was hidden. Now a redeploy
stops the old containers, a server that answers without the model is stopped and then given up on within
minutes, and the evaluator says what the model server did."""

from __future__ import annotations

import io
import json
import time
from types import SimpleNamespace

import pytest

from opentrain.kernel import progress
from opentrain.recipes.backends import modal_backend as mb
from opentrain.serve.serving import Endpoint

REAL_RETIRE = mb._retire_containers  # captured before the autouse stub replaces it in each test


class _Answers:
    """A server that is up and lists ``names``."""

    def __init__(self, names):
        self.names, self.calls = names, 0

    def Request(self, url, headers=None):  # noqa: N802 - mirrors urllib.request
        return url

    def urlopen(self, req, timeout=None):
        self.calls += 1
        return io.BytesIO(json.dumps({"data": [{"id": n} for n in self.names]}).encode())


class _Clock:
    def __init__(self):
        self.t = 1_000_000.0

    def time(self):
        return self.t

    def sleep(self, s):
        self.t += s


def test_a_server_answering_without_the_model_is_stopped_then_given_up_on(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(mb, "time", SimpleNamespace(time=clock.time, sleep=clock.sleep, strftime=time.strftime,
                                                    localtime=time.localtime))
    monkeypatch.setattr(mb, "serving_key", lambda: "k")
    retired: list[bool] = []
    monkeypatch.setattr(mb, "_retire_containers", lambda base, say, graceful=True: retired.append(graceful) or 1)
    fake = _Answers(["base"])
    start = clock.time()
    with progress.reporting(None), pytest.raises(mb.ModalError) as err:
        mb._wait(Endpoint(base_url="https://x.modal.run/v1", model="job-v1"), start + 1500, start, progress.say,
                 fake, base="Qwen/Qwen3.5-9B")
    waited = clock.time() - start
    assert mb.STALE_GIVE_UP_S <= waited < mb.STALE_GIVE_UP_S + 30  # minutes, not the cold start's 25
    assert retired == [False]  # stopped once, hard
    text = str(err.value)
    assert "serves ['base'], not job-v1" in text and "older deployment" in text


def test_the_model_showing_up_ends_the_wait(monkeypatch):
    monkeypatch.setattr(mb, "serving_key", lambda: "k")
    monkeypatch.setattr(mb, "_retire_containers", lambda *a, **k: pytest.fail("nothing to stop"))
    with progress.reporting(None):
        mb._wait(Endpoint(base_url="https://x.modal.run/v1", model="job-v1"), time.time() + 60, time.time(),
                 progress.say, _Answers(["base", "job-v1"]), base="Qwen/Qwen3.5-9B")


@pytest.fixture
def modal_state(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENTRAIN_MODAL_STATE", str(tmp_path / "modal.json"))
    monkeypatch.setenv("OPENTRAIN_AUTH_FILE", str(tmp_path / "auth.json"))
    monkeypatch.delenv(mb.KEY_ENV, raising=False)
    monkeypatch.setattr(mb, "_live", {})
    monkeypatch.setattr(mb, "_gpu_of", {})
    monkeypatch.setattr(mb, "_live_url", lambda base: "unknown")
    monkeypatch.setattr(mb, "deploy", lambda base, adapters=None, gpu=None: "https://x--y.modal.run")
    retired: list[str] = []
    monkeypatch.setattr(mb, "_retire_containers", lambda base, say, graceful=True: retired.append(base) or 1)
    return retired


def test_adding_an_adapter_stops_the_previous_deployments_containers(modal_state):
    retired = modal_state
    mb.endpoint("Qwen/Qwen3.5-9B")  # first deploy: nothing older to stop
    assert retired == []
    mb.endpoint("Qwen/Qwen3.5-9B")  # unchanged: no redeploy
    assert retired == []
    ep = mb.endpoint("Qwen/Qwen3.5-9B", "job-v1", 32)  # the trained model joins: redeploy, old ones stopped
    assert retired == ["Qwen/Qwen3.5-9B"] and ep.model == "job-v1"


def test_retire_stops_only_this_servers_containers(monkeypatch):
    calls: list[list[str]] = []
    rows = [{"Container ID": "ta-1", "App Name": "opentrain-serve-qwen-qwen3-5-9b"},
            {"Container ID": "ta-2", "App Name": "opentrain-serve-qwen-qwen3-5-4b"},
            {"Container ID": "ta-3", "App Name": "opentrain-serve-qwen-qwen3-5-9b"}]

    def run(cmd, **kw):
        calls.append(cmd)
        out = json.dumps(rows) if cmd[3:5] == ["container", "list"] else ""
        return SimpleNamespace(returncode=0, stdout=out, stderr="")

    monkeypatch.setattr(mb.subprocess, "run", run)
    said: list[str] = []
    assert REAL_RETIRE("Qwen/Qwen3.5-9B", said.append) == 2
    stops = [c for c in calls if c[3:5] == ["container", "stop"]]
    assert [c[6] for c in stops] == ["ta-1", "ta-3"] and all("--graceful" in c for c in stops)
    assert said and "stopped 2 container(s)" in said[0]


def test_retire_never_raises_when_modal_cannot_be_asked(monkeypatch):
    def boom(cmd, **kw):
        raise OSError("no modal")

    monkeypatch.setattr(mb.subprocess, "run", boom)
    assert REAL_RETIRE("Qwen/Qwen3.5-9B", lambda _: None) == 0


def test_the_evaluator_says_what_the_model_server_did(monkeypatch, tmp_path, capsys):
    from opentrain.evals import process
    from opentrain.recipes import service

    def fail(self, version):
        raise mb.ModalError("https://x.modal.run/v1 is up but serves ['base'], not job-v1, after 300s")

    monkeypatch.setattr(service.RunService, "__init__", lambda self, *a, **k: None)
    monkeypatch.setattr(service.RunService, "t_eval_request", fail)
    assert process.main(["--state", str(tmp_path), "--version", "v1"]) == 2
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["error"].startswith("the model server:") and "serves ['base'], not job-v1" in out["error"]


def test_other_evaluator_errors_stay_inside(monkeypatch, tmp_path):
    from opentrain.evals import process
    from opentrain.recipes import service

    def fail(self, version):
        raise RuntimeError("could carry a sealed task's text")

    monkeypatch.setattr(service.RunService, "__init__", lambda self, *a, **k: None)
    monkeypatch.setattr(service.RunService, "t_eval_request", fail)
    with pytest.raises(RuntimeError):
        process.main(["--state", str(tmp_path), "--version", "v1"])
