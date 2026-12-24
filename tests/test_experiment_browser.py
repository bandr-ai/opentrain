"""Real browser + real server, entirely local scripted job evidence. Opt in explicitly."""
import os
import subprocess
import threading
import time
from pathlib import Path

import pytest

from opentrain.app import artifacts
from opentrain.kernel import plan
from opentrain.kernel.engines.scripted import ScriptedProvider
from opentrain.kernel.progress import event
from opentrain.server.app import person_link_code
from opentrain.server.service import cookie_key_path


@pytest.mark.skipif(not os.environ.get("OT_BROWSER_TESTS"), reason="opt-in browser integration")
def test_experiment_browser(live, tmp_path):
    project = live.hub.project(live.proj)
    client = live.client(live.proj)
    ScriptedProvider.register("browser-experiment", [["Fixture ready"]])
    sid = client.post("/api/session", {"title": "Experiment browser", "model": "scripted/browser-experiment"})["id"]
    plan.set_plan(project, sid, "fixture", [{"kind": "sample_base", "label": "Try two tasks"}])
    artifacts.save(project.state, session_id=sid, kind="research", tab="live", title="Testing import fixes",
                   blocks=[{"type": "flow", "steps": [{"label": "Read examples", "state": "done"},
                                                     {"label": "Check imports", "state": "todo"}]}])
    history = client.post("/api/session", {"title": "Research history", "model": "scripted/browser-experiment"})["id"]
    msg = project.store.create("message", {"role": "assistant", "session_id": history, "finish": "stop"})
    for title in ("Review sessions", "Record query"):
        project.store.create("part", {"type": "tool", "message_id": msg["id"], "session_id": history,
                                      "tool": {"name": "read", "state": "completed", "title": title, "input": {}}})
    plan.set_plan(project, history, "comparison", [
        {"kind": "train", "label": "Train candidate"},
        {"kind": "eval", "label": "Evaluate base", "parallel_group": "compare"},
        {"kind": "eval", "label": "Evaluate candidate", "parallel_group": "compare"},
    ])
    plan.approve(project, history)
    release = tmp_path / "release"
    stop = threading.Event()

    def work(ctx):
        event({"event": "begin", "tasks": ["a", "b"], "n": 1})
        event({"event": "end", "id": "a", "task": "a", "at": time.time(), "reward": 0})
        event({"event": "agent-start", "id": "b", "task": "b", "at": time.time()})
        while not release.exists():
            ctx.check()
            if stop.wait(.02):
                return {}
        event({"event": "end", "id": "b", "task": "b", "at": time.time(), "reward": 0})
        return {"attempts": 2, "passed": 0, "ungraded": 0}

    def launch():
        while not plan.show(project, sid)["approved"]:
            if stop.wait(.02):
                return
        job = project.services["jobs"].start_local(sid, "sample", "Two-task experiment", work)
        plan.link(project, sid, "s1", job["id"])

    thread = threading.Thread(target=launch, daemon=True)
    thread.start()
    root = Path(__file__).resolve().parents[1]
    key = cookie_key_path().read_bytes()[:32]  # each code signs in one browser, once
    codes = {name: person_link_code(key) for name in ("OT_E2E_SIGNIN", "OT_E2E_SIGNIN_2")}
    try:
        result = subprocess.run(["node", "--test", "e2e/experiment.test.mjs"], cwd=root / "web",
                                env={**os.environ, "OT_EXPERIMENT_URL": f"{live.url}/#/c/{sid}",
                                     "OT_HISTORY_URL": f"{live.url}/#/c/{history}", "OT_EXPERIMENT_RELEASE": str(release),
                                     **codes},
                                capture_output=True, text=True, timeout=60)
        assert result.returncode == 0, result.stdout + result.stderr
    finally:
        stop.set()
        release.touch()
        thread.join(3)
