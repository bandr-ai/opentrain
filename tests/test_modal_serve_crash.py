"""A Modal model server that crashes while starting: its serve flags survive the image's ENV, its own log
streams into the job log (``-f``, not a one-off fetch), and the wait ends at the crash with the traceback
instead of asking for 25 minutes and blaming a cold start."""

from __future__ import annotations

import base64
import json
import time

import pytest

from opentrain.kernel import failures, progress
from opentrain.recipes.backends import modal_backend
from opentrain.recipes.models import vllm_tool_args
from opentrain.serve.serving import Endpoint

# What Modal printed for the Qwen3.5-4B server on 2026-12-08, once per failed start.
CRASH = """Traceback (most recent call last):
  File "/root/opentrain_modal.py", line 330, in serve
    cmd += json.loads(os.environ.get("OT_SERVE_ARGS") or "[]")  # tool-call and reasoning parsers
json.decoder.JSONDecodeError: Expecting ',' delimiter: line 1 column 136 (char 135)
Function fu-FGGTRFKjZ3wezVwtdEjdsN failed during startup.
Runner failed with exception: JSONDecodeError("Expecting ',' delimiter: line 1 column 136 (char 135)")
""".splitlines()


def test_serve_flags_survive_the_backslashes_a_dockerfile_env_drops():
    args = vllm_tool_args("Qwen/Qwen3.5-4B")
    assert '{"enable_thinking": false}' in args  # nested JSON: the case that broke
    raw = json.dumps(args)
    with pytest.raises(json.JSONDecodeError):
        json.loads(raw.replace("\\", ""))  # what the plain JSON became inside the container
    sent = base64.b64encode(raw.encode()).decode()
    assert sent.replace("\\", "") == sent and json.loads(base64.b64decode(sent)) == args


def test_the_server_log_is_streamed_with_follow(monkeypatch):
    seen = []

    class _Proc:
        stdout = iter(["INFO Downloading weights\n"])

        def wait(self):
            return 0

        def poll(self):
            return 0

    def popen(cmd, **kw):
        seen.append(cmd)
        return _Proc()

    monkeypatch.setattr(modal_backend.subprocess, "Popen", popen)
    lines: list[str] = []
    monkeypatch.setattr(modal_backend, "_modal_installed", lambda: True)
    log = modal_backend.ServerLog("opentrain-serve-x", lines.append).start()
    deadline = time.time() + 2
    while not lines and time.time() < deadline:
        time.sleep(0.01)
    log.stop()
    assert seen and seen[0][-4:] == ["logs", "-f", "--timestamps", "opentrain-serve-x"]
    assert lines == ["server: INFO Downloading weights"]


def test_a_startup_crash_is_noted_once_and_progress_bars_are_dropped():
    lines: list[str] = []
    log = modal_backend.ServerLog("app", lines.append)
    for ln in ["Loading safetensors checkpoint shards:  50%|█████     | 1/2", *CRASH, *CRASH, *CRASH]:
        log.line(ln)
    assert log.crash == "Function fu-FGGTRFKjZ3wezVwtdEjdsN failed during startup."
    assert len(lines) == len(CRASH)  # the repeats are not said again
    assert not any("%|" in ln for ln in lines)


class _Never:
    def __init__(self):
        self.calls = 0

    def Request(self, url, headers=None):  # noqa: N802 - mirrors urllib.request
        return url

    def urlopen(self, req, timeout=None):
        self.calls += 1
        raise OSError("503 Service Unavailable")


def test_the_wait_ends_at_a_crash_with_the_traceback_and_says_so(monkeypatch):
    monkeypatch.setattr(modal_backend, "serving_key", lambda: "k")
    log = modal_backend.ServerLog("app", lambda _: None)
    for ln in CRASH:
        log.line(ln)
    fake = _Never()
    t0 = time.time()
    with progress.reporting(None), pytest.raises(modal_backend.ModalError) as err:
        modal_backend._wait(Endpoint(base_url="https://x.modal.run/v1", model="base"), time.time() + 1500,
                            time.time(), progress.say, fake, log)
    assert time.time() - t0 < 2 and fake.calls == 0
    text = str(err.value)
    assert "opentrain_modal.py\", line 330" in text and "JSONDecodeError" in text
    f = failures.classify([], text)
    assert f["kind"] == "server_crash" and "longer" not in f["fix"].split("A retry")[0]
    assert "fails the same way" in f["fix"]


def test_a_wait_that_runs_out_carries_the_servers_last_lines(monkeypatch):
    monkeypatch.setattr(modal_backend, "serving_key", lambda: "k")
    monkeypatch.setattr(modal_backend.time, "sleep", lambda _: None)
    log = modal_backend.ServerLog("app", lambda _: None)
    log.line("INFO Downloading model weights")
    with progress.reporting(None), pytest.raises(modal_backend.ModalError) as err:
        modal_backend._wait(Endpoint(base_url="https://x.modal.run/v1", model="base"), time.time() + 0.05,
                            time.time(), progress.say, _Never(), log)
    text = str(err.value)
    assert "Downloading model weights" in text and text.rstrip().endswith("503 Service Unavailable")
    f = failures.classify([], text)
    assert f["kind"] == "cold_start" and "traceback" in f["fix"]


def test_lines_from_an_earlier_start_are_not_shown_as_news():
    """`modal app logs -f` replays the app's last lines: on Dec 8 an hour-old "Application startup complete"
    showed up while the server was still cold for 8 more minutes."""
    from datetime import datetime

    lines: list[str] = []
    since = datetime.fromisoformat("2026-12-08 04:29:00+00:00").timestamp()
    log = modal_backend.ServerLog("app", lines.append, since=since)
    log.line("2026-12-08 09:18:00+05:30 (APIServer pid=4) INFO: Application startup complete.")  # 03:48 UTC
    log.line("2026-12-08 10:00:10+05:30 (APIServer pid=4) INFO: Starting vLLM API server")  # 04:30 UTC
    log.line("no stamp at all")
    assert lines == ["server: (APIServer pid=4) INFO: Starting vLLM API server", "server: no stamp at all"]


def test_a_python_without_modal_says_so_instead_of_waiting_blind(monkeypatch):
    """Dec 8: the server ran from a checkout without `modal`; the job printed "No module named modal" as a
    server line and went on waiting 4 minutes, and every bill stayed an estimate."""
    monkeypatch.setattr(modal_backend, "_modal_installed", lambda: False)
    monkeypatch.setattr(modal_backend.subprocess, "Popen", lambda *a, **k: pytest.fail("ran modal without it"))
    lines: list[str] = []
    modal_backend.ServerLog("app", lines.append)._run()
    assert len(lines) == 1 and "no `modal` package" in lines[0] and "pip install modal" in lines[0]


def test_a_vllm_command_that_dies_while_starting_is_a_startup_crash():
    """vLLM's CLI dying at argument parsing (2026-12-12: the adapters folder hidden by a volume reload) leaves the
    container up with nothing on the port: its traceback ends the wait, not the startup timeout."""
    from opentrain.recipes.backends import modal_backend

    log = modal_backend.ServerLog("app", lambda _: None)
    log.line('2026-12-12T00:41:11+05:30   File "/usr/local/bin/vllm", line 10, in <module>')
    assert log.crash


def test_the_evaluator_process_sends_what_the_scoring_code_says_to_the_job_log(capsys):
    """The server's own log while it starts is said inside the evaluator process: it reaches the job log."""
    from opentrain.kernel.progress import LOG_PREFIX, log_line, reporting, say

    with reporting(log_line):
        say("vLLM exited with code 1 while starting")
    assert LOG_PREFIX in capsys.readouterr().err
