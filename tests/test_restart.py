"""The server restarts itself cleanly (the agent asks with server_restart, never from its shell): the
turn that asked ends first, every turn is ended before the stores close, and the successor waits for the
old server to let go of the home instead of exiting on "another OpenTrain server already uses it"."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from opentrain.kernel.home import OwnerLock, ServerBusy
from opentrain.kernel.tool import ToolError
from opentrain.kernel.tools import ops
from opentrain.server import service
from opentrain.server.app import Hub


@pytest.mark.parametrize("command", [
    "modal container stop -y ta-01ABC", "opentrain stop", "cd x && .venv/bin/opentrain web",
    "(sleep 4; python -c 'from opentrain.server.service import ensure; ensure(60)') & opentrain stop",
    "pkill -f opentrain.server", "python -m opentrain.server --service",
])
def test_the_shell_refuses_half_measures(command):
    assert ops.refused(command)


@pytest.mark.parametrize("command", ["modal app list", "opentrain status", "git commit -m 'stop it'", "ls opentrain/"])
def test_the_shell_allows_the_rest(command):
    assert ops.refused(command) is None


def test_stop_waits_until_the_old_server_is_gone(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENTRAIN_SERVICE_FILE", str(tmp_path / "service.json"))
    # a stand-in server that takes a moment to shut down after SIGTERM, as the real one does
    code = "import signal,sys,time\nsignal.signal(signal.SIGTERM, lambda *a: (time.sleep(1.0), sys.exit(0)))\ntime.sleep(60)"
    proc = subprocess.Popen([sys.executable, "-c", code, "opentrain.server"])  # busy: its command line says what it is
    time.sleep(0.5)
    reg = service.Registration(url="http://127.0.0.1:1", pid=proc.pid, version="x", password="p")
    t0 = time.time()
    assert service.stop(reg, wait=10)
    assert time.time() - t0 >= 0.8 and proc.poll() is not None


def test_a_server_with_a_long_command_line_is_still_known_as_ours(monkeypatch):
    monkeypatch.setenv("COLUMNS", "80")  # Python's readline sets it on Linux; ps cuts a command line there
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)#" + "x" * 200, "opentrain.server"])
    try:
        assert service.ours(service.Registration(url="http://127.0.0.1:1", pid=proc.pid, version="x", password="p"))
    finally:
        proc.kill()
        proc.wait()


def test_a_successor_waits_for_the_home(tmp_path, monkeypatch):
    from opentrain import server

    monkeypatch.setenv("OPENTRAIN_HOME", str(tmp_path / "home"))
    held = OwnerLock(tmp_path / "home")
    held.acquire("http://old")
    with pytest.raises(ServerBusy):
        OwnerLock(tmp_path / "home").acquire("http://new")
    served = []

    async def fake_serve(*a, **k):
        served.append(True)

    monkeypatch.setattr(server, "_serve", fake_serve)
    import threading

    threading.Timer(0.6, held.release).start()
    t0 = time.time()
    assert server.run("127.0.0.1", 0, lock_wait=10) == 0
    assert served and time.time() - t0 >= 0.5
    held.acquire("http://old")  # and without a wait it gives up at once, as before
    assert server.run("127.0.0.1", 0, lock_wait=0) == 1
    held.release()


def _project(hub, tasks):
    runner = SimpleNamespace(tasks=tasks, cut_left=lambda timeout: asyncio.sleep(0))
    return SimpleNamespace(services={"runner": runner, "jobs": SimpleNamespace(contexts={})},
                           store=SimpleNamespace(get=lambda kind, oid: {}), directory=os.getcwd())


def test_restart_waits_for_the_turn_that_asked_then_stops():
    async def go():
        hub = Hub(None)
        hub.loop, hub.stop_event = asyncio.get_running_loop(), asyncio.Event()
        turn = asyncio.get_running_loop().create_task(asyncio.sleep(0.3))
        hub.by_state["p"] = _project(hub, {"s": turn})
        hub.request_restart("code changed", after=turn)
        await asyncio.sleep(0.1)
        assert not hub.stop_event.is_set()  # the asking turn is still writing its reply
        await asyncio.wait_for(hub.stop_event.wait(), 2)
        assert turn.done() and hub.restart_requested == "code changed"

    asyncio.run(go())


def test_shutdown_ends_turns_before_the_stores_close():
    async def go():
        hub = Hub(None)
        ended = []

        async def turn():
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                ended.append("turn recorded how it ended")
                raise

        t = asyncio.get_running_loop().create_task(turn())
        await asyncio.sleep(0)
        hub.by_state["p"] = _project(hub, {"s": t})
        await hub.end_turns(timeout=2)
        assert ended and t.done()

    asyncio.run(go())


def _ctx(hub, service_mode=True, jobs=()):
    hub.service_mode = service_mode
    hub.local_jobs = lambda: list(jobs)
    asked = []
    hub.request_restart = lambda why, after=None: asked.append(why)
    project = SimpleNamespace(services={"hub": hub, "runner": SimpleNamespace(tasks={})})
    return SimpleNamespace(project=project, session_id="s"), asked


def test_server_restart_refuses_what_it_cannot_do_cleanly():
    ctx, asked = _ctx(Hub(None), service_mode=False)
    with pytest.raises(ToolError, match="foreground"):
        ops._server_restart(ctx, "x")
    ctx, asked = _ctx(Hub(None), jobs=[{"id": "j1", "kind": "sample", "title": "36 tasks"}])
    with pytest.raises(ToolError, match="j1"):
        ops._server_restart(ctx, "x")
    assert not asked
    ops._server_restart(ctx, "x", force=True)  # with the person's agreement
    ctx, asked = _ctx(Hub(None))
    out = ops._server_restart(ctx, "edited harbor.py")
    assert asked == ["edited harbor.py"] and "end" in out.output.lower()


def test_status_says_which_code_runs_and_when_it_is_stale(monkeypatch):
    """Dec 8: the agent said "it's running the new code" twice when it was not."""
    from opentrain.kernel.tools import train

    out = train.server_code()
    assert out["code"].endswith("opentrain") and "python" in out and "restart_needed" not in out
    monkeypatch.setattr(train, "_LOADED", 0.0)  # every file is newer than the code that runs
    out = train.server_code()
    assert out["restart_needed"] and out["edited_since_start"]


def test_status_names_the_running_code_only_on_opentrain_itself(monkeypatch, tmp_path):
    """Install path, branch and dirty files are OpenTrain's internals: a training chat is not told them."""
    from opentrain.kernel.tools import paths, train

    monkeypatch.setattr(train, "_chat_goal", lambda ctx: None)
    monkeypatch.setattr(train, "project_status", lambda project, sid=None: {})
    ctx = SimpleNamespace(project=SimpleNamespace(directory=tmp_path), session_id="s")
    assert "server" not in train.status(ctx)
    monkeypatch.setattr(paths, "is_opentrain", lambda project: True)
    assert train.status(ctx)["server"]["code"].endswith("opentrain")


@pytest.mark.parametrize("command", [
    "cd proj\nmodal deploy app.py", "set -e\n\ncd proj && \\\n  modal deploy app.py",
    "cat > note.md <<'EOF'\nhello\nEOF\nmodal deploy app.py", "# it's a launch\nmodal deploy app.py"])
def test_a_launch_on_any_line_of_a_script_is_seen(command):
    """A shell ends a command at a line end; read as one line, everything after the first line was its arguments."""
    from opentrain.kernel.tools.command import paid_launch

    assert paid_launch(command) == "modal deploy"


@pytest.mark.parametrize("command", [
    "cat > run.sh <<'EOF'\nmodal deploy app.py\nEOF", "cat <<EOF > run.sh\nif x; then\nmodal deploy app.py\nfi\nEOF",
    "echo 'first\nmodal deploy app.py'", "ls  # then\n# modal deploy app.py", "grep -n \"x\nmodal deploy\" docs"])
def test_text_that_mentions_a_launch_is_not_one(command):
    from opentrain.kernel.tools.command import paid_launch

    assert paid_launch(command) is None
