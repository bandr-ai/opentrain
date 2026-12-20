"""Dec 10, After: OpenTrain redeployed the 9B server with the trained adapter, but the base-only container
from Before was still warm. It answered every readiness check ("models: base") and every check kept it warm,
so the deployment with v1 never started; the wait ran 25 minutes and its error was hidden.

Now the server is the base model on its GPUs and nothing else: an adapter loads by name on its first request
(no redeploy), the readiness check loads it and says plainly when it cannot, an outdated server is replaced
once with its old containers stopped, and the evaluator says what the model server did."""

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


class _HTTPError(Exception):
    def __init__(self, code, body):
        super().__init__(f"HTTP Error {code}")
        self.code, self._body = code, body

    def read(self):
        return self._body.encode()


class _Answers:
    """A server that is up and lists ``names``; asking it for a token from ``model`` answers with ``load``:
    "ok", or an HTTP code (404: no such adapter where it looks, 400: found but vLLM refused it)."""

    def __init__(self, names, load="ok"):
        self.names, self.load, self.calls, self.loads = names, load, 0, 0

    def Request(self, url, data=None, headers=None, method=None):  # noqa: N802 - mirrors urllib.request
        return url

    def urlopen(self, req, timeout=None):
        self.calls += 1
        if req.endswith("/completions"):
            self.loads += 1
            if self.load == "ok":
                return io.BytesIO(b'{"choices": [{"text": "!"}]}')
            raise _HTTPError(self.load, '{"error": {"message": "LoRA adapter job-v1 does not exist"}}'
                             if self.load == 404 else
                             '{"error": {"message": "LoRA adapter \'job-v1\' was found but could not be loaded."}}')
        return io.BytesIO(json.dumps({"data": [{"id": n} for n in self.names]}).encode())


class _Clock:
    def __init__(self):
        self.t = 1_000_000.0

    def time(self):
        return self.t

    def sleep(self, s):
        self.t += s


def test_the_wait_loads_the_adapter_on_a_running_base_server(monkeypatch):
    monkeypatch.setattr(mb, "serving_key", lambda: "k")
    monkeypatch.setattr(mb, "_retire_containers", lambda *a, **k: pytest.fail("nothing to stop"))
    fake = _Answers(["base"])
    with progress.reporting(None):
        mb._wait(Endpoint(base_url="https://x.modal.run/v1", model="job-v1"), time.time() + 60, time.time(),
                 progress.say, fake, base="Qwen/Qwen3.5-9B")
    assert fake.loads == 1


def test_an_adapter_vllm_refuses_fails_at_once_with_its_reason(monkeypatch):
    monkeypatch.setattr(mb, "serving_key", lambda: "k")
    fake = _Answers(["base"], load=400)
    t0 = time.time()
    with progress.reporting(None), pytest.raises(mb.ModalError) as err:
        mb._wait(Endpoint(base_url="https://x.modal.run/v1", model="job-v1"), time.time() + 1500, time.time(),
                 progress.say, fake, base="Qwen/Qwen3.5-9B")
    assert time.time() - t0 < 2 and "could not load" in str(err.value) and "found but could not be loaded" in str(err.value)


def test_a_server_that_cannot_find_the_adapter_is_stopped_then_given_up_on(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(mb, "time", SimpleNamespace(time=clock.time, sleep=clock.sleep, strftime=time.strftime,
                                                    localtime=time.localtime))
    monkeypatch.setattr(mb, "serving_key", lambda: "k")
    retired: list[bool] = []
    monkeypatch.setattr(mb, "_retire_containers", lambda base, say, graceful=True: retired.append(graceful) or 1)
    fake = _Answers(["base"], load=404)
    start = clock.time()
    with progress.reporting(None), pytest.raises(mb.ModalError) as err:
        mb._wait(Endpoint(base_url="https://x.modal.run/v1", model="job-v1"), start + 1500, start, progress.say,
                 fake, base="Qwen/Qwen3.5-9B")
    waited = clock.time() - start
    assert mb.STALE_GIVE_UP_S <= waited < mb.STALE_GIVE_UP_S + 30  # minutes, not the cold start's 25
    assert retired == [False]  # stopped once, hard
    text = str(err.value)
    assert "cannot serve job-v1" in text and "/vol/adapters/job-v1" in text and "does not exist" in text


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


def test_a_new_adapter_needs_no_redeploy_and_an_outdated_server_is_replaced_once(modal_state, tmp_path):
    retired = modal_state
    deployed: list[dict] = []
    mb.deploy = lambda base, adapters=None, gpu=None: deployed.append(dict(adapters or {})) or "https://x--y.modal.run"
    # A server deployed before adapters loaded at runtime (it named its adapters at start):
    (tmp_path / "modal.json").write_text(json.dumps({"Qwen/Qwen3.5-9B": {
        "url": "https://x--y.modal.run", "adapters": {}, "gpu": ["L40S"], "deployed": 1.0}}))
    mb.endpoint("Qwen/Qwen3.5-9B")
    assert deployed == [{}] and retired == ["Qwen/Qwen3.5-9B"]  # replaced once, its old containers stopped
    ep = mb.endpoint("Qwen/Qwen3.5-9B", "job-v1", 32)  # the trained model joins: nothing redeploys
    assert deployed == [{}] and retired == ["Qwen/Qwen3.5-9B"] and ep.model == "job-v1"
    with pytest.raises(mb.ModalError, match="rank"):
        mb.endpoint("Qwen/Qwen3.5-9B", "job-big", 128)


def test_the_server_loads_adapters_by_name_from_the_volume():
    cmd = mb.modal_serve_command("Qwen/Qwen3.5-9B", {"job-v1": 32})
    assert "--enable-lora" in cmd and "--lora-modules" not in cmd
    app = (mb.APP_FILE).read_text()
    assert "_runtime_adapter_env(ADAPTERS)" in app and "vol.reload()" in app
    assert '"VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True", "VLLM_LORA_RESOLVER_CACHE_DIR": adapters_dir' in app


def test_retire_stops_only_this_servers_containers(monkeypatch):
    calls: list[list[str]] = []
    # ``modal container list --json`` as Modal's CLI writes it: each column's name in snake case
    rows = [{"container_id": "ta-1", "app_id": "ap-1", "app_name": "opentrain-serve-qwen-qwen3-5-9b",
             "start_time": "2026-12-20T10:00:00+00:00"},
            {"container_id": "ta-2", "app_id": "ap-2", "app_name": "opentrain-serve-qwen-qwen3-5-4b",
             "start_time": "2026-12-20T10:00:00+00:00"},
            {"container_id": "ta-3", "app_id": "ap-1", "app_name": "opentrain-serve-qwen-qwen3-5-9b",
             "start_time": "2026-12-20T10:01:00+00:00"}]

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


def test_a_stopped_server_says_so_instead_of_evaluator_diagnostic(monkeypatch, tmp_path, capsys):
    """Dec 10, 22:23: After asked for the 9B server the person had stopped; serving wraps ServerStopped in
    ServingError, which came out as 19 lines of "evaluator diagnostic"."""
    from opentrain.evals import process
    from opentrain.recipes import service
    from opentrain.serve.serving import ServingError

    def fail(self, version):
        raise ServingError("the Qwen/Qwen3.5-9B server on Modal was stopped at 19:13 (stopped by the agent on "
                           "the person's request). ... call serving_start")

    monkeypatch.setattr(service.RunService, "__init__", lambda self, *a, **k: None)
    monkeypatch.setattr(service.RunService, "t_eval_request", fail)
    assert process.main(["--state", str(tmp_path), "--version", "v1"]) == 2
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert "was stopped at 19:13" in out["error"] and "serving_start" in out["error"]


def test_other_evaluator_errors_stay_inside(monkeypatch, tmp_path):
    from opentrain.evals import process
    from opentrain.recipes import service

    def fail(self, version):
        raise RuntimeError("could carry a sealed task's text")

    monkeypatch.setattr(service.RunService, "__init__", lambda self, *a, **k: None)
    monkeypatch.setattr(service.RunService, "t_eval_request", fail)
    with pytest.raises(RuntimeError):
        process.main(["--state", str(tmp_path), "--version", "v1"])
