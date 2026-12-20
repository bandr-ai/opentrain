"""Work in the user's own environment is a run like any other: job_command, attach, and what shell leaves behind."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path


def _call(c, tool, **inp):
    return c.post("/api/outside/call", {"name": tool, "input": inp})


def _job_id(r):
    assert not r["is_error"], r["output"]
    return r["output"].split("job ")[1].split(" ")[0]


def _wait(c, jid, timeout=30):
    return json.loads(_call(c, "job_wait", job_id=jid, timeout=timeout)["output"])


def test_a_command_runs_as_a_job_with_its_log_and_progress(live):
    c = live.client(live.proj)
    jid = _job_id(_call(c, "job_command", title="rollout", command="for i in 1 2 3; do echo \"episode $i/3\"; done",
                        progress_regex=r"episode (\d+)/(\d+)"))
    job = _wait(c, jid)
    assert job["state"] == "succeeded", job
    assert job["progress"] == 1.0
    logs = _call(c, "job_logs", job_id=jid)["output"]
    assert "episode 3/3" in logs


def test_a_metric_the_script_prints_is_kept_as_self_scored_against_its_job(live):
    c = live.client(live.proj)
    line = json.dumps({"metric": "reward", "value": 0.5, "higher_is_better": True})
    jid = _job_id(_call(c, "job_command", title="own eval", command=f"echo '{line}'"))
    job = _wait(c, jid)
    assert job["state"] == "succeeded", job
    from opentrain.evals.frozen import report_line, self_scored
    from opentrain.kernel.state import state_dir

    own = self_scored(state_dir(live.proj))
    assert [e["job"] for e in own] == [jid] and own[0]["scores"] == [{"metric": "reward", "value": 0.5,
                                                                     "higher_is_better": True}]
    assert f"self-scored (not frozen) by job {jid}: reward 0.5" in report_line(state_dir(live.proj))


def test_a_failing_command_fails_its_job_with_the_last_lines(live):
    c = live.client(live.proj)
    jid = _job_id(_call(c, "job_command", title="bad", command="echo boom; exit 3"))
    job = _wait(c, jid)
    assert job["state"] == "failed" and "exit code 3" in job["error"] and "boom" in job["error"]


def test_stopping_a_command_job_ends_its_whole_process_group(live):
    c = live.client(live.proj)
    marker = live.proj / "child.pid"
    jid = _job_id(_call(c, "job_command", title="long", command=f"sleep 300 & echo $! > {marker}; wait"))
    for _ in range(50):
        if marker.exists() and marker.read_text().strip():
            break
        time.sleep(0.1)
    child = int(marker.read_text())
    _call(c, "job_stop", job_id=jid)
    job = _wait(c, jid)
    assert job["state"] == "cancelled"
    time.sleep(0.5)
    try:
        os.kill(child, 0)
        alive = True
    except ProcessLookupError:
        alive = False
    assert not alive


def test_a_paid_command_needs_an_approved_plan_step(live):
    c = live.client(live.proj)
    r = _call(c, "job_command", title="grok on 40 tasks", command="true", cost_usd=5)
    assert r["is_error"] and "plan" in r["output"].lower()


def test_attach_follows_a_process_already_running(live):
    c = live.client(live.proj)
    log = live.proj / "outside.log"
    p = subprocess.Popen(["bash", "-c", f"echo started > {log}; sleep 1; echo done >> {log}"], start_new_session=True)
    jid = _job_id(_call(c, "job_command", title="outside run", attach_pid=p.pid, log_path="outside.log"))
    p.wait()
    job = _wait(c, jid)
    assert job["state"] == "succeeded", job
    assert "done" in _call(c, "job_logs", job_id=jid)["output"]


def test_what_shell_leaves_running_becomes_a_job(tmp_path):
    import asyncio
    import threading
    from types import SimpleNamespace

    from opentrain.kernel.jobs import JobContext
    from opentrain.kernel.tools.general import _shell

    class Jobs:
        def __init__(self):
            self.store = SimpleNamespace(update=lambda *a, **k: None)
            self.lines, self.done = [], threading.Event()

        def append_log(self, _id, line):
            self.lines.append(line)

        def logs(self, _id, tail=200):
            return self.lines[-tail:]

        def start_local(self, sid, kind, title, fn, **kw):
            def run():
                self.result = fn(JobContext(self, "job_x"))
                self.done.set()
            threading.Thread(target=run, daemon=True).start()
            return {"id": "job_x"}

    jobs = Jobs()
    project = SimpleNamespace(directory=tmp_path, state=tmp_path / ".opentrain", services={"jobs": jobs})
    ctx = SimpleNamespace(project=project, session_id="s", agent=SimpleNamespace(name="train"),
                          progress=lambda **k: None)
    r = asyncio.run(_shell(ctx, "nohup bash -c 'sleep 1; echo finished' > left.log 2>&1 &"))
    assert "follows them as job job_x" in r.output
    assert jobs.done.wait(20)
    assert "finished" in "\n".join(jobs.lines)
    quick = asyncio.run(_shell(ctx, "echo hi"))
    assert "follows them" not in quick.output


def test_a_worker_left_running_by_the_command_keeps_its_job_open(live):
    c = live.client(live.proj)
    jid = _job_id(_call(c, "job_command", title="launcher", command="(sleep 2; echo worker done) & echo launched"))
    job = _wait(c, jid)
    assert job["state"] == "succeeded"
    assert "worker done" in _call(c, "job_logs", job_id=jid)["output"]


def test_bad_inputs_are_refused_before_anything_is_reserved_or_run(live):
    c = live.client(live.proj)
    r = _call(c, "job_command", title="x", command="true", progress_regex="(unclosed")
    assert r["is_error"] and "progress_regex" in r["output"]
    r = _call(c, "job_command", title="x", command="true", usd_per_hour=3.0)
    assert r["is_error"] and "cost_usd" in r["output"]
    r = _call(c, "job_command", title="x", command="true", log_path=".opentrain/heldout/t1/instruction.md")
    assert r["is_error"] and "sealed" in r["output"]


def test_a_command_still_running_after_a_server_restart_is_followed_again(tmp_path):
    import threading
    from types import SimpleNamespace

    from opentrain.kernel.jobs import JobContext
    from opentrain.kernel.tools.command import resume

    class Jobs:
        def __init__(self):
            self.store = SimpleNamespace(update=lambda *a, **k: None)
            self.lines, self.done, self.kw = [], threading.Event(), {}
            self.project = SimpleNamespace(directory=tmp_path, state=tmp_path / ".opentrain")

        def append_log(self, _id, line):
            self.lines.append(line)

        def logs(self, _id, tail=200):
            return self.lines[-tail:]

        def start_local(self, sid, kind, title, fn, **kw):
            self.kw = kw

            def run():
                self.result = fn(JobContext(self, kw["job_id"]))
                self.done.set()
            threading.Thread(target=run, daemon=True).start()
            return {"id": kw["job_id"]}

    log = tmp_path / "run.log"
    log.write_text("before the restart\n")
    proc = subprocess.Popen(["bash", "-c", f"sleep 1; echo after the restart >> {log}"], start_new_session=True)
    threading.Thread(target=proc.wait, daemon=True).start()  # reaped, as an orphan is after the server is gone
    jobs = Jobs()
    j = {"id": "job_1", "kind": "command", "pid": proc.pid, "log_path": str(log), "title": "rollout",
         "session_id": "s", "workdir": str(tmp_path)}
    assert resume(jobs, j) and jobs.kw["job_id"] == "job_1"  # the same job carries on
    assert jobs.done.wait(15)
    assert "after the restart" in jobs.lines and "before the restart" not in jobs.lines
    assert not resume(jobs, j)  # once it has ended there is nothing to follow: it is marked failed as before


def test_a_job_with_a_bill_is_priced_before_it_runs(live, tmp_path):
    """2026-12-17 audit: a cost_command job ran as free, outside the plan and the ledger."""
    from opentrain.kernel.tools.command import read_cost

    c = live.client(live.proj)
    bill = live.proj / "bill.txt"
    bill.write_text("spent: $0.42\n")
    r = _call(c, "job_command", title="gateway run", command="echo working", cost_command=f"cat {bill}",
              cost_source="litellm")
    assert r["is_error"] and "needs cost_usd" in r["output"]
    assert read_cost(f"cat {bill}", live.proj) == 0.42  # the biller's figure, read as the job runs


def test_a_crash_piped_through_tee_fails_its_job(live):
    """2026-12-08: `python train.py 2>&1 | tee log` crashed, the pipe exited 0, the job said succeeded."""
    c = live.client(live.proj)
    jid = _job_id(_call(c, "job_command", title="piped", command="(echo working; exit 7) | tee out.log"))
    job = _wait(c, jid)
    assert job["state"] == "failed" and "exit code 7" in job["error"]


def test_exit_zero_with_a_crash_at_the_end_of_the_log_fails_its_job(live):
    c = live.client(live.proj)
    script = ("echo step 1/2; echo 'Traceback (most recent call last):'; echo '  File \"x.py\", line 3'; "
              "echo 'RuntimeError: Engine core initialization failed'; exit 0")
    job = _wait(c, _job_id(_call(c, "job_command", title="swallowed", command=script)))
    assert job["state"] == "failed" and "Engine core initialization failed" in job["error"]


def test_job_logs_are_readable_and_lead_with_the_known_fix(live):
    c = live.client(live.proj)
    script = ("printf '\\033[31mred\\033[0m\\n'; echo '╭──── Traceback ────╮'; "
              "echo '│ ❱ 1393 │ wait_for_engine_startup( │'; echo '╰───────────────────╯'; "
              "echo 'RuntimeError: flashinfer sampling_from_probs JIT failed'; exit 1")
    jid = _job_id(_call(c, "job_command", title="noisy", command=script))
    assert _wait(c, jid)["state"] == "failed"
    out = _call(c, "job_logs", job_id=jid)["output"]
    assert "\x1b[" not in out and "╭" not in out and "╰" not in out
    assert "wait_for_engine_startup(" in out and "red" in out
    assert out.startswith("Crash in this log") and "VLLM_USE_FLASHINFER_SAMPLER=0" in out


def test_the_agent_is_sent_to_the_verbs_not_into_opentrains_source(tmp_path):
    """2026-12-08: open-weight engines spent half their shell and read calls reading OpenTrain's code."""
    import types

    import opentrain
    from opentrain.kernel.tools.paths import reads_own_source

    src = str(Path(opentrain.__file__).resolve().parent)
    user = types.SimpleNamespace(directory=tmp_path)
    assert reads_own_source(user, f"sed -n 1,180p {src}/recipes/backends/gpu_train.py")
    assert reads_own_source(user, "cat .venv/lib/python3.12/site-packages/opentrain/evals/datasets.py")
    assert not reads_own_source(user, "python train.py && cat out.log")
    from opentrain.kernel.skills import bundled_dir

    assert not reads_own_source(user, f"{bundled_dir().resolve()}/post-train/references/debug.md")
    assert not reads_own_source(types.SimpleNamespace(directory=Path(src).parent.parent), f"cat {src}/cli.py")


def test_asking_python_where_opentrain_is_or_a_relative_path_into_it_is_refused_too(tmp_path):
    """2026-12-10 audit: the check matched the package path literally, so asking Python for the source got
    through."""
    import types

    import opentrain
    from opentrain.kernel.tools.paths import reads_own_source

    user = types.SimpleNamespace(directory=tmp_path)
    for cmd in ['python -c "import inspect, opentrain.kernel.loop as m; print(inspect.getsource(m))"',
                'cat $(python -c "import opentrain, os; print(os.path.dirname(opentrain.__file__))")/ot/__init__.py',
                "pip show -f opentrain-cli | grep opentrain",
                "cat /opt/venv/lib/python3.12/dist-packages/opentrain/cli.py"]:
        assert reads_own_source(user, cmd, tmp_path), cmd
    pkg = Path(opentrain.__file__).resolve().parent
    rel = os.path.relpath(pkg / "cli.py", tmp_path)
    assert reads_own_source(user, f"head {rel}", tmp_path)
    assert not reads_own_source(user, "python -c 'import inspect, mylib; print(inspect.getsource(mylib))'", tmp_path)
    assert not reads_own_source(user, "ls ./data && cat ../notes.txt", tmp_path)


def test_a_search_of_the_project_leaves_out_opentrains_code_and_its_own_path_reads_it(tmp_path):
    import types

    import pytest

    import opentrain
    from opentrain.kernel.tool import ToolError
    from opentrain.kernel.tools.general import _glob, _grep

    ctx = types.SimpleNamespace(project=types.SimpleNamespace(directory=tmp_path, state=tmp_path / "state"))
    pkg = str(Path(opentrain.__file__).resolve().parent)
    # searching OpenTrain's code by its path is asked for: it is read-only, not hidden
    assert "cli.py" in _glob(ctx, pattern="cli.py", path=pkg).output
    assert "def " in _grep(ctx, pattern="def main", path=pkg).output
    from opentrain.kernel.tools.paths import guard

    with pytest.raises(ToolError, match="read-only"):
        guard(ctx.project, Path(pkg) / "cli.py", write=True)
    (tmp_path / "train.py").write_text("def main(): pass\n")
    (tmp_path / "lib").symlink_to(pkg)  # a link into the package from the project: its files are left out
    assert _glob(ctx, "*.py").output == "train.py"
    assert _grep(ctx, "def ").output.startswith("train.py:")
    assert "lib/" not in _grep(ctx, "def ").output


def test_a_finished_training_run_says_where_its_weights_are(tmp_path):
    from opentrain.evals.registry import Registry
    from opentrain.kernel.jobs import weights_line

    v = Registry(tmp_path).add(run_id="r1", base_model="Qwen/Qwen3-4B", backend="modal",
                               checkpoint="modal-volume://opentrain/adapters/job_1/final")
    line = weights_line(tmp_path, {"version": v.version})
    assert "modal-volume://opentrain/adapters/job_1/final" in line and "ship promote" in line
    assert weights_line(tmp_path, {}) is None and weights_line(tmp_path, None, "v99") is None


def test_modal_servers_are_remembered_per_account_and_environment(tmp_path, monkeypatch):
    from opentrain.recipes.backends import modal_backend as mb

    monkeypatch.delenv("OPENTRAIN_MODAL_STATE", raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-one")
    monkeypatch.setenv("MODAL_ENVIRONMENT", "main")
    a = mb._deployments_path()
    monkeypatch.setenv("MODAL_ENVIRONMENT", "bench")
    b = mb._deployments_path()
    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-two")
    c = mb._deployments_path()
    assert len({a, b, c}) == 3 and "ak-" not in str(a)


# ---------------------------------------------------------------- a paid script beside a recipe run dataset trains


def _chat(tmp_path, method="sft"):
    from types import SimpleNamespace

    from opentrain.kernel.project import Project
    from opentrain.recipes import recipe as rc

    p = Project(tmp_path)
    sid = p.store.create("session", {"title": "run"})["id"]
    if method:
        rc.write_meta(p, sid, {"recipe_design": {"recipe": {"id": "r1", "method": method, "base_model": "org/base-4b",
                                                            "training": {"method": method, "settings": {}}},
                                                 "at": 1}})
    return p, sid, SimpleNamespace(project=p, session_id=sid)


def test_the_built_in_trainer_note_is_said_once_per_recipe_and_only_when_run_dataset_trains_it(tmp_path):
    from opentrain.kernel.tools.command import builtin_note
    from opentrain.recipes import recipe as rc

    p, sid, ctx = _chat(tmp_path)
    first = builtin_note(ctx)
    assert first and "sft on org/base-4b" in first and "`run dataset`" in first and "runs as asked" in first
    assert "VLLM_USE_FLASHINFER_SAMPLER" in first and "smoke" in first  # what the trainer already does, said
    assert builtin_note(ctx) is None  # once per chat
    rc.write_meta(p, sid, {"recipe_design": {"recipe": {"id": "r2", "method": "rl", "base_model": "org/base-4b",
                                                        "training": {"method": "rl", "settings": {}}}, "at": 2}})
    assert "rl on org/base-4b" in (builtin_note(ctx) or "")  # a new recipe: said again

    for method in (None, "prompt", "custom"):  # no recipe, no weights trained, a method run dataset has none for
        assert builtin_note(_chat(tmp_path / str(method), method)[2]) is None


def test_a_paid_script_hears_the_note_once_and_an_unpaid_one_never(live):
    from opentrain.kernel import plan
    from opentrain.kernel.engines.scripted import ScriptedProvider
    from opentrain.recipes import recipe as rc

    (live.proj / "opentrain.jsonc").write_text('{"review": {"minutes": 0}}')  # no reviewer taking the script's turns
    project = live.hub.project(live.proj)
    c = live.client(live.proj)
    s = c.post("/api/session", {"model": "scripted/main",
                                "permissions": [{"action": "*", "resource": "*", "effect": "allow"}]})
    rc.write_meta(project, s["id"], {"recipe_design": {"recipe": {"id": "r1", "method": "sft",
                                                                  "training": {"method": "sft", "settings": {}}},
                                                       "at": 1}})
    plan.set_plan(project, s["id"], "own script", [{"kind": "command", "label": "train", "estimate_usd": 1.0},
                                                   {"kind": "command", "label": "again", "estimate_usd": 1.0}])
    plan.approve(project, s["id"])
    run = {"tool": "job_command", "input": {"title": "train", "command": "echo hi", "cost_usd": 0.5,
                                            "expected_minutes": 1}}
    free = {"tool": "job_command", "input": {"title": "look", "command": "echo hi"}}
    ScriptedProvider.register("main", [[free], [run], [run], ["done"]])
    c.post(f"/api/session/{s['id']}/prompt", {"text": "go"})
    c.post(f"/api/session/{s['id']}/wait", {"timeout": 30})
    outs = [p["tool"] for m in c.get(f"/api/session/{s['id']}/message") for p in m["parts"]
            if p["type"] == "tool" and p["tool"]["name"] == "job_command"]
    assert len(outs) == 3 and all(o["state"] == "completed" for o in outs), outs
    said = ["`run dataset`" in o["output"] for o in outs]
    assert said == [False, True, False], [o["output"] for o in outs]
