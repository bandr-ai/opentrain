"""Guards that make a coding run fail fast and plainly instead of looping: Docker must be running, broken
sealed environments are set aside instead of blocking every score, only coding turns are trained, a failed
job is not followed by a push to carry on, and Tinker SFT takes fewer, larger steps."""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from opentrain.evals import harbor
from opentrain.evals.harbor import docker_problem  # the real check, imported before conftest stands in for it


def _docker(monkeypatch, *, installed=True, returncode=0, stdout="27.3.1\n", stderr="", raises=None):
    monkeypatch.setattr(harbor.shutil, "which", lambda name: "/usr/local/bin/docker" if installed else None)

    def run(cmd, **kw):
        if raises:
            raise raises
        return subprocess.CompletedProcess(cmd, returncode, stdout, stderr)

    monkeypatch.setattr(harbor.subprocess, "run", run)


def test_docker_installed_but_not_running_is_caught_before_any_container(monkeypatch):
    _docker(monkeypatch, returncode=1, stdout="",
            stderr="Cannot connect to the Docker daemon at unix:///var/run/docker.sock. Is the docker daemon running?")
    problem = docker_problem()
    assert problem and "not running" in problem and "Is the docker daemon running" in problem


def test_docker_missing_slow_and_running(monkeypatch):
    _docker(monkeypatch, installed=False)
    assert "not installed" in docker_problem()
    _docker(monkeypatch, raises=subprocess.TimeoutExpired(["docker", "info"], 15))
    assert "did not answer" in docker_problem()
    _docker(monkeypatch)
    assert docker_problem() is None


def test_harbor_refuses_to_start_when_docker_is_down(tmp_path, monkeypatch):
    monkeypatch.setattr(harbor.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(harbor, "docker_problem", lambda: "Docker is installed but not running")
    with pytest.raises(harbor.HarborError, match="not running"):
        harbor.run([], work=tmp_path, env="docker")


def test_auto_placement_falls_back_when_docker_is_down(monkeypatch):
    from opentrain.kernel.tools import train

    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(harbor, "docker_problem", lambda: "Docker is installed but not running")
    assert train._where("auto", "base") == "local"
    with pytest.raises(train.ToolError, match="not running"):
        train._where("docker", "base")
    monkeypatch.setattr(harbor, "docker_problem", lambda: None)
    assert train._where("auto", "base") == "docker"


class _Task(SimpleNamespace):
    def digest(self):
        return "d-" + self.task_id


def _evaluator(tmp_path):
    from opentrain.evals.evaluator import Evaluator

    ev = Evaluator.__new__(Evaluator)
    ev.where, ev.excluded = "docker", {}
    return ev


def test_a_few_broken_sealed_environments_are_set_aside_not_blocking(tmp_path):
    ev = _evaluator(tmp_path)
    tasks = [_Task(task_id=f"t{i}") for i in range(12)]
    known = {t.digest(): {"ok": True, "why": ""} for t in tasks}
    known["d-t3"] = {"ok": False, "why": "reference fails"}
    known["d-t7"] = {"ok": False, "why": "reference fails"}
    known["d-t9"] = {"ok": False, "why": "doing nothing passes"}
    said = []
    kept = ev._set_aside(tasks, known, said.append)
    assert [t.task_id for t in kept] == [f"t{i}" for i in range(12) if i not in (3, 7, 9)]
    assert ev.excluded == {"reference fails": 2, "doing nothing passes": 1}
    assert "set aside 3 of 12" in said[0] and "t3" not in said[0]  # reasons, never the sealed tasks


def test_too_many_broken_sealed_environments_still_refuse(tmp_path):
    from opentrain.evals.evaluator import EvalBroken

    ev = _evaluator(tmp_path)
    tasks = [_Task(task_id=f"t{i}") for i in range(8)]
    known = {t.digest(): {"ok": i >= 3, "why": "" if i >= 3 else "reference fails"} for i, t in enumerate(tasks)}
    with pytest.raises(EvalBroken, match="3 of 8 .*reference fails"):
        ev._set_aside(tasks, known, lambda _: None)


def test_container_proofs_are_kept_between_scores(tmp_path):
    from opentrain.evals.evaluator import control_failure

    ev = _evaluator(tmp_path)
    ev.heldout = SimpleNamespace(root=tmp_path)
    assert ev._proofs() == {}
    ev._save_proofs({"d-t1": {"task": "t1", "ok": False, "why": "reference fails"}})
    assert ev._proofs()["d-t1"]["why"] == "reference fails"
    assert control_failure(harbor.Proof(reference=False, noop=False)) == "reference fails"
    assert control_failure(harbor.Proof(reference=True, noop=True)) == "doing nothing passes"
    assert control_failure(None) == "did not run"


def _session(*spans):
    msgs = [{"role": "system", "content": "pi"}]
    meta_spans = []
    for i, edits in enumerate(spans):
        start = len(msgs)
        msgs += [{"role": "user", "content": f"request {i}"}, {"role": "assistant", "content": f"answer {i}"}]
        meta_spans.append({"request": i, "start": start, "end": len(msgs), "edits": edits})
    return {"messages": msgs, "meta": {"kind": "session", "edits": any(spans), "requests": meta_spans}}


def test_only_coding_requests_are_trained_and_chat_sessions_are_dropped():
    from opentrain.recipes.data.recipe import edits_only

    coding = _session(False, True, False)
    chat = _session(False, False)
    kept, why = edits_only([("traces", coding), ("traces", chat)], None, {})
    assert [ex for _, ex in kept] == [coding] and why == "changes no file"
    trained = [m["content"] for m in coding["messages"] if m["role"] == "assistant" and m.get("train", True)]
    assert trained == ["answer 1"]  # the question before and after stays as context only


def test_coding_only_is_the_default_recipe():
    from opentrain.recipes.data.recipe import DataRecipe

    assert "edits_only" in DataRecipe.parse(None).filters


def test_no_push_to_carry_on_after_a_failed_job():
    from opentrain.kernel.loop import Runner

    assert Runner._last_job_failed([{"state": "failed"}, {"state": "succeeded"}])
    assert not Runner._last_job_failed([{"state": "succeeded"}, {"state": "failed"}])
    assert not Runner._last_job_failed([])
    assert Runner._last_job_failed([{"state": "cancelled"}])  # a cancel is the person deciding too


def test_tinker_sft_takes_larger_steps_unless_asked():
    from opentrain.kernel.plugs import trainer_defaults

    assert trainer_defaults("tinker", None) == {"batch_size": 16}
    assert trainer_defaults("tinker", "rl") == {} and trainer_defaults("modal", "sft") == {}


def test_sessions_without_per_request_edit_info_are_left_alone():
    from opentrain.recipes.data.recipe import edits_only

    row = _session(False)
    del row["meta"]["requests"][0]["edits"]
    kept, _ = edits_only([("traces", row)], None, {})
    assert kept == [("traces", row)] and all(m.get("train", True) for m in row["messages"])


def _project(tmp_path):
    from opentrain.kernel.project import Project

    project = Project(tmp_path, state=tmp_path / "state")
    return project, project.create_session()["id"]


def _job(project, sid, state, error="", created=1.0, kind="eval", title="score base on held-out"):
    return project.store.create("job", {"session_id": sid, "kind": kind, "title": title, "state": state,
                                        "error": error, "time": {"created": created}})


def test_a_job_that_failed_twice_the_same_way_is_not_started_a_third_time(tmp_path):
    from opentrain.kernel.jobs import Jobs
    from opentrain.kernel.tool import ToolError

    project, sid = _project(tmp_path)
    jobs = Jobs(project, loop=None)
    refused = "ToolError: 3 sealed task environments failed reference/noop controls in docker"
    _job(project, sid, "failed", refused, 1.0)
    jobs._refuse_repeat(sid, "eval", "score base on held-out")  # once is not a pattern
    _job(project, sid, "failed", refused, 2.0)
    with pytest.raises(ToolError, match="failed 2 times in a row"):
        jobs._refuse_repeat(sid, "eval", "score base on held-out")
    jobs._refuse_repeat(sid, "mine", "mine sessions into tasks")  # another job is not held back
    project.store.create("inbox", {"session_id": sid, "text": "Docker is open now, try again", "synthetic": False,
                                   "time": {"created": 3.0}})
    jobs._refuse_repeat(sid, "eval", "score base on held-out")  # the person spoke: their call


def test_different_failures_do_not_count_as_a_loop(tmp_path):
    from opentrain.kernel.jobs import Jobs

    project, sid = _project(tmp_path)
    _job(project, sid, "failed", "endpoint 503", 1.0)
    _job(project, sid, "failed", "3 sealed task environments failed", 2.0)
    Jobs(project, loop=None)._refuse_repeat(sid, "eval", "score base on held-out")


def test_starting_a_score_says_sft_is_ready_alongside(tmp_path):
    from opentrain.kernel import plan
    from opentrain.kernel.tools.train import _sft_ready_alongside

    project, sid = _project(tmp_path)
    ctx = SimpleNamespace(project=project, session_id=sid)
    plan.set_plan(project, sid, "coding", [{"kind": "train", "label": "SFT"},
                                           {"kind": "eval", "label": "Score the base"}])
    assert _sft_ready_alongside(ctx) == ""  # not approved: nothing runs
    plan.approve(project, sid)
    hint = _sft_ready_alongside(ctx)
    assert '"SFT"' in hint and "does not wait for this job" in hint
    _job(project, sid, "running", kind="train", title="sft")
    assert _sft_ready_alongside(ctx) == ""  # training already runs


def test_a_busy_laptop_gets_few_containers_and_says_why():
    from opentrain.evals.machine import Machine, fit

    # this Mac during the RFT run: 15 cores at load 9.3, 4 GB free, Docker Desktop given 8.3 GB
    busy = Machine(cores=15, load=9.25, total_gb=24.0, free_gb=4.0, docker_cpus=15, docker_gb=8.3)
    n, why = fit(8, busy)
    assert n == 2 and "held to 2 by free memory" in why and "load 9.2" in why


def test_an_idle_machine_runs_what_was_asked_within_dockers_limits():
    from opentrain.evals.machine import Machine, fit

    idle = Machine(cores=15, load=1.0, total_gb=24.0, free_gb=16.0, docker_cpus=15, docker_gb=8.3)
    assert fit(4, idle)[0] == 4
    assert fit(16, idle)[0] == 4  # Docker's 8.3 GB holds (8.3 - 1) / 1.5 = 4 containers
    swapping = Machine(cores=15, load=2.0, total_gb=24.0, free_gb=1.2)
    assert fit(8, swapping)[0] == 1


def test_the_person_can_override_the_guess(monkeypatch):
    from opentrain.evals.machine import Machine, fit

    monkeypatch.setenv("OPENTRAIN_MAX_CONTAINERS", "3")
    n, why = fit(8, Machine(cores=2, load=2.0, total_gb=8.0, free_gb=1.0))
    assert n == 3 and "OPENTRAIN_MAX_CONTAINERS" in why


def test_the_limit_in_the_global_config_is_read_at_each_job(monkeypatch):
    import json

    from opentrain.evals.machine import Machine, fit
    from opentrain.kernel.config import global_dir

    roomy = Machine(cores=64, load=0.0, total_gb=256.0, free_gb=200.0)
    assert fit(8, roomy)[0] == 8
    global_dir().mkdir(parents=True, exist_ok=True)
    (global_dir() / "opentrain.json").write_text(json.dumps({"max_containers": 5}))
    n, why = fit(8, roomy)  # no restart: the next job sees the new limit
    assert n == 5 and "max_containers in" in why and "opentrain.json" in why
    monkeypatch.setenv("OPENTRAIN_MAX_CONTAINERS", "3")  # the environment still wins
    n, why = fit(8, roomy)
    assert n == 3 and why.endswith("(OPENTRAIN_MAX_CONTAINERS)")


def test_pi_gets_the_served_window_of_a_catalog_model(tmp_path):
    from opentrain.recipes.models import serve_context

    window = serve_context("Qwen/Qwen3.5-4B")
    # the untrained base is served as "base": its id comes from the Trainfile
    ctx = harbor.model_context(tmp_path, "base", "Qwen/Qwen3.5-4B")
    assert ctx == {"context_window": str(window), "max_output_tokens": str(min(8192, window // 4))}
    assert int(ctx["context_window"]) - int(ctx["max_output_tokens"]) >= 16384  # the turn that got a 400
    assert harbor.model_context(tmp_path, "some/unknown-model") == {}


def test_a_tinker_peft_id_keeps_its_own_window(tmp_path):
    model = "tinker://abc:train:0/sampler_weights/v1:peft:65536"
    assert harbor.model_context(tmp_path, model, "Qwen/Qwen3.5-4B") == {"context_window": "65536"}


def test_harbor_runs_no_more_containers_than_the_machine_fits(tmp_path, monkeypatch):
    from opentrain.evals import machine

    monkeypatch.setattr(harbor.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(harbor, "docker_concurrency", lambda n: n)
    monkeypatch.setattr(machine, "read", lambda docker=True: machine.Machine(
        cores=8, load=6.0, total_gb=16.0, free_gb=8.0, docker_cpus=8, docker_gb=8.0))
    monkeypatch.setattr(harbor, "materialize", lambda f, root: root / Path(f).name)
    seen = {}

    def capture(cmd, *args, **kw):
        seen["n"] = cmd[cmd.index("-n") + 1]
        return -1, "timeout"

    monkeypatch.setattr(harbor, "_execute", capture)
    with pytest.raises(harbor.HarborError):  # the stand-in run produces no trials
        harbor.run([tmp_path / f"t{i}" for i in range(10)], work=tmp_path, env="docker", concurrent=8)
    assert seen["n"] == "1"  # 2 idle cores, a quarter kept for the person


def test_a_cloud_sandbox_error_retries_once_but_a_model_timeout_never(tmp_path, monkeypatch):
    monkeypatch.setattr(harbor.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(harbor, "materialize", lambda f, root: root / Path(f).name)
    seen = {}

    def capture(cmd, *args, **kw):
        seen.update(cmd=cmd, retries=kw["secrets_env"][harbor.SETUP_RETRIES])
        return -1, "timeout"

    monkeypatch.setattr(harbor, "_execute", capture)
    with pytest.raises(harbor.HarborError):
        harbor.run([tmp_path / "t1"], work=tmp_path, env="modal")
    cmd = seen["cmd"]
    assert cmd[cmd.index("--max-retries") + 1] == "1"
    included = [cmd[i + 1] for i, w in enumerate(cmd) if w == "--retry-include"]
    assert included == ["ConflictError"] and seen["retries"] == "1"  # a box that never came up: harbor_bridge
    with pytest.raises(harbor.HarborError):
        harbor.run([tmp_path / "t1"], work=tmp_path, env="docker")
    assert "--max-retries" not in seen["cmd"] and seen["retries"] == "1"
