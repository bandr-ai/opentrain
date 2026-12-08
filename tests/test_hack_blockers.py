"""What stood between Hack Hour and a first real run: a refused client signature (403, Cloudflare 1010) read as a
model that cannot be reached, thinking left on in containers, and endpoint failures scored as the model's fails."""

from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path

import pytest

from opentrain import USER_AGENT
from opentrain.evals import harbor
from opentrain.evals.runtime.direct import DirectRunner, ModelError
from opentrain.kernel.plugs import Attempt, Endpoint
from opentrain.recipes.models import vllm_tool_args


def test_every_model_call_names_opentrain_and_a_1010_says_why(monkeypatch):
    runner = DirectRunner(Endpoint("https://edge.example/v1", "m", "OT_TEST_KEY"), retries=0)
    monkeypatch.setenv("OT_TEST_KEY", "k")
    assert runner._headers()["User-Agent"] == USER_AGENT and USER_AGENT.startswith("opentrain/")
    sent = {}

    def refuse(req, timeout=None):
        sent.update(dict(req.header_items()))
        raise urllib.error.HTTPError(req.full_url, 403, "Forbidden", {}, io.BytesIO(b"error code: 1010\n"))

    monkeypatch.setattr("urllib.request.urlopen", refuse)
    with pytest.raises(ModelError, match="Cloudflare edge refused this client's signature"):
        runner.complete([{"role": "user", "content": "hi"}], timeout=5)
    assert sent["User-agent"] == USER_AGENT  # never Python-urllib, whatever opener the process has


def test_a_reasoning_model_is_served_and_driven_with_thinking_off(tmp_path, monkeypatch):
    args = vllm_tool_args("Qwen/Qwen3.5-4B")
    i = args.index("--default-chat-template-kwargs")
    assert json.loads(args[i + 1]) == {"enable_thinking": False}
    monkeypatch.setattr(harbor.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(harbor, "materialize", lambda f, root: root / Path(f).name)
    seen = {}

    def capture(cmd, *args, **kw):
        seen["cmd"] = cmd
        return -1, "timeout"

    monkeypatch.setattr(harbor, "_execute", capture)
    with pytest.raises(harbor.HarborError):
        harbor.run([tmp_path / "t1"], agent="pi", env="docker", work=tmp_path / "w", model="m",
                   base_url="http://x/v1", api_key_env="K")
    assert "thinking=off" in seen["cmd"]


def test_an_attempt_the_endpoint_refused_is_ungraded_not_a_fail(monkeypatch):
    from opentrain.evals import sample
    from opentrain.evals.sample import filter_tasks

    class Refused:
        name = "base"

        def attempt(self, instruction, ws, *, task_id, timeout):
            return Attempt(task_id=task_id, model="base", passed=None, seconds=0.0,
                           error="model call failed: HTTP 403", end_reason="model_error")

    class Box:
        def __enter__(self):
            return Path(".")

        def __exit__(self, *a):
            return False

    ran = []
    monkeypatch.setattr(sample, "fresh_checkout", lambda task: Box())
    monkeypatch.setattr(sample.ws_mod, "run_tests", lambda *a, **k: ran.append(1))

    class Task:
        task_id, instruction = "t1", "fix it"

    att = sample.attempt_task(Task(), Refused())
    assert att.passed is None and not att.graded and not ran  # no verdict, the tests never ran
    ok = Attempt(task_id="t1", model="base", passed=False, seconds=1.0, end_reason="finished")
    rep = filter_tasks([att, ok])
    assert rep.rates["t1"] == (0, 1)  # the refused attempt does not count as a 0
