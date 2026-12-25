"""Model folders a command job wrote are recorded whatever its end: a job that saved weights and then crashed,
hit its timeout, or was followed again after a server restart still wrote them, and the deliverable says how the
job that wrote each folder ended."""

from __future__ import annotations

import json
import subprocess
import threading
import time
from types import SimpleNamespace

from harness import NO_GRAPH

from opentrain.evals import candidates
from opentrain.kernel.state import state_dir

SAVE = ("mkdir -p models/m && echo '{\"model_type\": \"llama\"}' > models/m/config.json "
        "&& : > models/m/model.safetensors")


def _call(c, tool, **inp):
    return c.post("/api/outside/call", {"name": tool, "input": inp})


def _job_id(r):
    assert not r["is_error"], r["output"]
    return r["output"].split("job ")[1].split(" ")[0]


def _wait(c, jid, timeout=30):
    return json.loads(_call(c, "job_wait", job_id=jid, timeout=timeout)["output"])


def test_a_job_that_saved_weights_then_failed_lists_the_folder_with_its_end(live):
    c = live.client(live.proj)
    jid = _job_id(_call(c, "job_command", view=NO_GRAPH, title="train then crash", command=f"{SAVE} && echo boom && exit 3"))
    assert _wait(c, jid)["state"] == "failed"
    (cand,) = candidates.listed(state_dir(live.proj))
    assert cand["where"] == "models/m" and cand["kind"] == "full model"
    (u,) = cand["used_by"]
    assert u["job"] == jid and u["job_state"] == "failed"
    readme = (live.proj / "opentrain-delivery" / "README.md").read_text()
    assert f"Written by job {jid}" in readme and "did not finish cleanly (failed)" in readme


def test_a_job_stopped_at_its_timeout_after_a_save_lists_the_folder_as_timed_out(live):
    c = live.client(live.proj)
    jid = _job_id(_call(c, "job_command", view=NO_GRAPH, title="slow", command=f"{SAVE} && sleep 60", timeout_minutes=0.03))
    assert _wait(c, jid)["state"] == "failed"
    (cand,) = candidates.listed(state_dir(live.proj))
    assert cand["used_by"][0]["job_state"] == "timed_out"


def test_a_job_that_succeeded_lists_its_folder_once_as_succeeded(live):
    c = live.client(live.proj)
    jid = _job_id(_call(c, "job_command", view=NO_GRAPH, title="train", command=SAVE))
    assert _wait(c, jid)["state"] == "succeeded"
    (cand,) = candidates.listed(state_dir(live.proj))
    assert [u["job_state"] for u in cand["used_by"]] == ["succeeded"]
    assert "did not finish cleanly" not in (live.proj / "opentrain-delivery" / "README.md").read_text()


def test_a_job_followed_again_after_a_restart_lists_the_folder_it_wrote(tmp_path):
    from opentrain.kernel.jobs import JobContext
    from opentrain.kernel.tools.command import resume

    proj = tmp_path / "proj"
    proj.mkdir()

    class Jobs:
        def __init__(self):
            self.records: dict[str, dict] = {}
            self.store = SimpleNamespace(update=lambda _k, i, f: self.records.setdefault(i, {}).update(f))
            self.lines, self.done = [], threading.Event()
            self.project = SimpleNamespace(directory=proj, state=proj / ".opentrain")

        def get(self, i):
            return dict(self.records.get(i) or {})

        def append_log(self, _id, line, own=False):
            self.lines.append(line)

        def logs(self, _id, tail=200):
            return self.lines[-tail:]

        def start_local(self, sid, kind, title, fn, **kw):
            def run():
                fn(JobContext(self, kw["job_id"]))
                self.done.set()
            threading.Thread(target=run, daemon=True).start()
            return {"id": kw["job_id"]}

    began = time.time() - 1
    proc = subprocess.Popen(["bash", "-c", f"sleep 1; {SAVE}"], cwd=proj, start_new_session=True)
    threading.Thread(target=proc.wait, daemon=True).start()  # reaped, as an orphan is after the server is gone
    jobs = Jobs()
    j = {"id": "job_1", "kind": "command", "pid": proc.pid, "title": "train", "session_id": "s",
         "workdir": str(proj), "began": began}
    jobs.records["job_1"] = dict(j)
    assert resume(jobs, j)
    assert jobs.done.wait(15)
    (cand,) = candidates.listed(proj / ".opentrain")
    assert cand["where"] == "models/m"
    assert cand["used_by"][0]["job"] == "job_1" and cand["used_by"][0]["job_state"] == "succeeded"
