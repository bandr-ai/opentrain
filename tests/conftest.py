from __future__ import annotations

import json
import subprocess
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

T0 = datetime(2026, 11, 1, 10, 0, 0, tzinfo=UTC)


def at(seconds: float) -> str:
    return (T0 + timedelta(seconds=seconds)).isoformat().replace("+00:00", "Z")


class SessionWriter:
    """Builds a Claude Code session log one event at a time, with exact timestamps."""

    def __init__(self, cwd: str, branch: str = "main", session_id: str = "s1"):
        self.cwd, self.branch, self.sid = cwd, branch, session_id
        self.records: list[dict] = []
        self._n = 0

    def _base(self, t: float, kind: str, **extra) -> dict:
        self._n += 1
        return {"type": kind, "timestamp": at(t), "cwd": self.cwd, "gitBranch": self.branch,
                "sessionId": self.sid, "uuid": f"u{self._n}", **extra}

    def prompt(self, t: float, text: str, **extra):
        self.records.append(self._base(t, "user", message={"role": "user", "content": text}, **extra))
        return self

    def say(self, t: float, text: str, model: str = "claude-opus-5-5", **extra):
        msg = {"role": "assistant", "model": model, "content": [{"type": "text", "text": text}]}
        self.records.append(self._base(t, "assistant", message=msg, **extra))
        return self

    def call(self, t: float, call_id: str, name: str = "Bash", **inp):
        msg = {"role": "assistant", "model": "claude-opus-5-5",
               "content": [{"type": "tool_use", "id": call_id, "name": name, "input": inp}]}
        self.records.append(self._base(t, "assistant", message=msg))
        return self

    def result(self, t: float, call_id: str, text: str = "ok", is_error: bool = False):
        block = {"type": "tool_result", "tool_use_id": call_id, "content": text, "is_error": is_error}
        self.records.append(self._base(t, "user", message={"role": "user", "content": [block]}))
        return self

    def write(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(json.dumps(r) for r in self.records) + "\n")
        return path


@pytest.fixture(autouse=True)
def _opentrain_home(tmp_path_factory, monkeypatch):
    """Every test gets its own OpenTrain home: nothing a test does reaches ~/.opentrain."""
    monkeypatch.setenv("OPENTRAIN_HOME", str(tmp_path_factory.mktemp("opentrain-home")))
    monkeypatch.setenv("OPENTRAIN_SEARXNG", "off")  # no test starts a Docker container
    monkeypatch.setenv("OPENTRAIN_CLAUDE_WEB", "off")  # nor runs Claude Code's web search
    monkeypatch.setenv("OPENTRAIN_RESEARCH", "off")  # `recipe design` goes straight to the recipe agent unless a test maps


@pytest.fixture(autouse=True)
def _no_key_checks(monkeypatch):
    """No test asks a provider whether a key works: every key is unchecked unless a test fakes the check."""
    from opentrain.kernel import walls

    monkeypatch.setattr(walls, "check_key", lambda var, key: "unchecked")
    walls._checked.clear()


@pytest.fixture(autouse=True)
def _no_model_listing(monkeypatch):
    """No test asks the CLIs installed here for their models behind a chat's back, nor sees another test's list."""
    from opentrain.kernel import helpers

    monkeypatch.setattr(helpers, "LISTING", helpers.Listing(lambda: ""))


@pytest.fixture(autouse=True)
def _no_modal_containers(monkeypatch):
    """No test stops real Modal containers: a redeploy's retirement of the old ones is recorded, not run."""
    from opentrain.recipes.backends import modal_backend

    monkeypatch.setattr(modal_backend, "_retire_containers", lambda base, say, graceful=True: 0)


@pytest.fixture(autouse=True)
def _offline_model_hub(_opentrain_home, monkeypatch):
    """Tests never ask the Hugging Face Hub about a model: it is unreachable unless a test fakes it. The
    placeholder models many tests serve (``Qwen/Q``, ``org/m``) have a size, as a real model on the Hub does."""
    from opentrain.recipes import models

    for fake in ("Qwen/Q", "org/m"):
        p = models._cache(fake)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"id": fake, "params_b": 1.5, "weights_gb": 3.1, "template_sha": None}))

    def offline(url, timeout=15):
        raise OSError("offline in tests")

    monkeypatch.setattr(models, "_fetch", offline)
    monkeypatch.setattr(models, "_HUB_MISS", {})  # what one test's Hub could not answer is not another's
    import urllib.request

    real = urllib.request.urlopen

    def no_hub(req, *a, **kw):  # the trainers' own checkpoint reads (gpu_train.hub_reader) too
        url = req.full_url if isinstance(req, urllib.request.Request) else str(req)
        if url.startswith("https://huggingface.co/"):
            raise OSError("offline in tests")
        return real(req, *a, **kw)

    monkeypatch.setattr(urllib.request, "urlopen", no_hub)
    from opentrain.recipes import research

    reads = research._PUBLIC.open  # the page reader's own opener

    def no_hub_page(req, *a, **kw):
        if req.full_url.startswith("https://huggingface.co/"):
            raise OSError("offline in tests")
        return reads(req, *a, **kw)

    monkeypatch.setattr(research._PUBLIC, "open", no_hub_page)


@pytest.fixture(autouse=True)
def _docker_daemon(monkeypatch):
    """Tests never ask the real Docker daemon whether it runs: Docker counts as running whenever the test's
    ``shutil.which`` finds it (tests of the real check import ``docker_problem`` before this patch)."""
    from opentrain.evals import harbor

    monkeypatch.setattr(harbor, "docker_problem", lambda: None if harbor.shutil.which("docker")
                        else "Docker is not installed or not on PATH")


@pytest.fixture(autouse=True)
def _roomy_machine(monkeypatch, tmp_path_factory):
    """Tests never read the real machine's load or memory: they get one with room for any container count
    (tests of the real reading import ``machine.read`` before this patch). Nor the person's container limit
    in their global opentrain.json."""
    from opentrain.evals import machine

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path_factory.mktemp("config")))

    monkeypatch.setattr(machine, "read", lambda docker=True: machine.Machine(
        cores=64, load=0.0, total_gb=256.0, free_gb=200.0, docker_cpus=64, docker_gb=200.0))
    monkeypatch.delenv("OPENTRAIN_MAX_CONTAINERS", raising=False)


@pytest.fixture(autouse=True)
def _recipe_designed(request, monkeypatch):
    """Every chat counts as having a designed recipe, so a test of training, pricing or planning need not run the
    recipe agent first. Tests of the recipe gate itself mark themselves ``no_recipe`` and get the real check."""
    if request.node.get_closest_marker("no_recipe"):
        return
    from opentrain.kernel.tools import train

    monkeypatch.setattr(train, "has_recipe", lambda project, session_id: True)


@pytest.fixture
def writer():
    return SessionWriter


@pytest.fixture(autouse=True)
def _gpu_registry(tmp_path_factory, monkeypatch):
    """Tests never touch the real list of running GPUs, and a test server never asks providers what runs (a
    command job lists the Modal workspace's apps; a test that needs a listing fakes it)."""
    from opentrain.serve import gpus

    monkeypatch.setenv("OPENTRAIN_GPUS_FILE", str(tmp_path_factory.mktemp("gpus") / "gpus.json"))
    monkeypatch.setenv("OPENTRAIN_GPU_RECONCILE", "0")
    monkeypatch.setenv("OPENTRAIN_MODAL_STATE", str(tmp_path_factory.mktemp("modal") / "modal.json"))
    monkeypatch.setattr(gpus, "_modal_apps", lambda: None)


def load_session(path: Path):
    """A Claude Code log read the way the miner reads it: as a trace, then a session."""
    from opentrain.data.sessions.from_traces import from_trace
    from opentrain.data.traces.readers import claude_code

    t = claude_code.read(str(path))
    return from_trace(t) if t else None


def git(repo: Path, *args: str, when: datetime | None = None) -> str:
    env = None
    if when is not None:
        import os

        env = {**os.environ, "GIT_AUTHOR_DATE": when.isoformat(), "GIT_COMMITTER_DATE": when.isoformat()}
    out = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True, env=env)
    return out.stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A repo with tests, committed an hour before T0."""
    r = tmp_path / "repos" / "widget"
    r.mkdir(parents=True)
    git(r, "init", "-q", "-b", "main")
    git(r, "config", "user.email", "t@example.com")
    git(r, "config", "user.name", "t")
    (r / "app.py").write_text("def f():\n    return 1\n")
    (r / "tests").mkdir()
    (r / "tests" / "test_app.py").write_text("from app import f\n\ndef test_f():\n    assert f() == 1\n")
    git(r, "add", ".")
    git(r, "commit", "-q", "-m", "base", when=T0 - timedelta(hours=1))
    return r


@pytest.fixture
def live(tmp_path, monkeypatch):
    """A running server whose default project is ``tmp_path / 'proj'``, with its own config, data
    and state homes so nothing of the real user's leaks in or out."""
    import sys

    for var in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME"):
        monkeypatch.setenv(var, str(tmp_path / var.lower()))
    for var in ("ANTHROPIC_API_KEY", "TINKER_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    sys.path.insert(0, str(Path(__file__).parent))
    from harness import LiveServer

    proj = tmp_path / "proj"
    proj.mkdir()
    srv = LiveServer(proj)
    srv.proj = proj
    yield srv
    srv.stop()


@pytest.fixture(autouse=True)
def _own_cookie_key(tmp_path, monkeypatch):
    """No test writes the real user's browser sign-in key."""
    monkeypatch.setenv("OPENTRAIN_COOKIE_KEY_FILE", str(tmp_path / "cookie.key"))


@pytest.fixture
def asking(monkeypatch):
    """Turn asking back on for this test: OpenTrain asks nothing by default (the agents allow everything
    except reading sealed data), but a person can ask for prompts in config; these tests cover that path."""
    rules = {k: "ask" for k in ("shell", "edit", "write", "spend", "upload", "job.start", "promote", "serve")}
    monkeypatch.setenv("OPENTRAIN_CONFIG_CONTENT", json.dumps({"permissions": rules}))


def stop_server(server) -> None:
    """Stop a test's local HTTP server without hanging: on Python 3.15 ``shutdown()`` can wait forever for
    ``serve_forever`` to notice. Ask, wait briefly, then close the socket either way."""
    t = threading.Thread(target=server.shutdown, daemon=True)
    t.start()
    t.join(2)
    server.server_close()


@pytest.fixture(autouse=True)
def _short_log_drain(monkeypatch):
    """A fake log client that never ends is waited for a moment, not the ten seconds a real one gets."""
    from opentrain.kernel import remote

    monkeypatch.setattr(remote, "DRAIN", 1.0)
