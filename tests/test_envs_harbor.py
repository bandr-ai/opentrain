"""Tasks as real containers: the environment a repo needs, the Harbor copy of a task, reading Harbor's results."""

from __future__ import annotations

import json
import subprocess
import tarfile
from pathlib import Path

import pytest

from opentrain.data import envs
from opentrain.evals import harbor


def _repo(tmp_path: Path, files: dict[str, str]) -> tuple[Path, str]:
    r = tmp_path / "repo"
    r.mkdir()
    subprocess.run(["git", "init", "-q", str(r)], check=True)
    for name, body in files.items():
        p = r / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body)
    subprocess.run(["git", "-C", str(r), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(r), "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "c"], check=True)
    head = subprocess.run(["git", "-C", str(r), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    return r, head


def test_a_uv_project_gets_its_lockfile_installed_before_the_code(tmp_path):
    r, c = _repo(tmp_path, {"pyproject.toml": '[project]\nname="x"\nrequires-python=">=3.13"\n', "uv.lock": "",
                            "x/__init__.py": ""})
    tc = envs.detect(r, c)
    assert tc.kind == "python" and tc.manager == "uv" and tc.base_image == "python:3.13-slim-bookworm"
    df = envs.dockerfile(tc)
    assert df.index("COPY deps/ ./") < df.index("uv sync --frozen --no-install-project") < df.index("COPY repo.tar /tmp/repo.tar")
    assert "--all-extras" not in df  # optional extras (GPU stacks) stay out of the image


def test_the_tests_folder_decides_where_dependencies_install(tmp_path):
    r, c = _repo(tmp_path, {"api/pyproject.toml": '[project]\nname="api"\n', "api/uv.lock": "", "README.md": ""})
    assert envs.project_dir("cd api && .venv/bin/python -m pytest -q") == "api"
    assert envs.project_dir("pytest -q") == ""
    tc = envs.detect(r, c, "cd api && .venv/bin/python -m pytest -q")
    assert tc.subdir == "api" and tc.manifests == ["api/pyproject.toml", "api/uv.lock"]
    assert "cd /app/api && UV_PROJECT_ENVIRONMENT=/app/api/.venv" in envs.dockerfile(tc)


def test_node_go_rust_and_plain_requirements_are_recognised(tmp_path):
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir(), (tmp_path / "c").mkdir(), (tmp_path / "d").mkdir()
    node, c1 = _repo(tmp_path / "a", {"package.json": "{}", "pnpm-lock.yaml": ""})
    go, c2 = _repo(tmp_path / "b", {"go.mod": "module x"})
    rust, c3 = _repo(tmp_path / "c", {"Cargo.toml": "[package]"})
    req, c4 = _repo(tmp_path / "d", {"requirements.txt": "pytest\n", "t.py": ""})
    assert (envs.detect(node, c1).kind, envs.detect(node, c1).manager) == ("node", "pnpm")
    assert envs.detect(go, c2).kind == "go" and envs.detect(rust, c3).kind == "rust"
    tc = envs.detect(req, c4)
    assert tc.manager == "pip" and any("-r /app/requirements.txt" in d for d in tc.deps)


def test_a_laptop_test_command_runs_unchanged_in_the_container(tmp_path):
    root = str((tmp_path / "proj").resolve())
    assert envs.container_command(f"cd {root} && .venv/bin/python -m pytest -q", root) == ".venv/bin/python -m pytest -q"
    assert envs.container_command(f"cd {root}/api && pytest", root) == "cd api && pytest"


def _task(tmp_path: Path, repo: Path, commit: str, name: str = "t1") -> Path:
    t = tmp_path / "tasks" / name
    (t / "tests").mkdir(parents=True)
    (t / "environment").mkdir()
    (t / "environment" / "Dockerfile").write_text("# Build context: environment/repo/ must hold that snapshot\n")
    (t / "instruction.md").write_text("fix it")
    cmd = f"cd {repo.resolve()} && pytest -q"
    (t / "task.toml").write_text(f'version = "1.0"\n[opentrain]\ntask_id = "{name}"\nrepo = "{repo}"\n'
                                 f'base_commit = "{commit}"\nreference_commit = "{commit}"\ntest_command = "{cmd}"\n')
    (t / "tests" / "test.sh").write_text(f"if ( {cmd} ); then echo 1; fi\n")
    (t / "controls.json").write_text("{}")
    return t


def test_materialize_adds_the_snapshot_and_makes_the_task_self_contained(tmp_path):
    r, c = _repo(tmp_path, {"requirements.txt": "", "m.py": "x = 1\n"})
    out = harbor.materialize(_task(tmp_path, r, c), tmp_path / "run")
    with tarfile.open(out / "environment" / "repo.tar") as tar:
        assert "m.py" in tar.getnames()
    assert "COPY repo.tar /tmp/repo.tar" in (out / "environment" / "Dockerfile").read_text()
    test_sh = (out / "tests" / "test.sh").read_text()
    assert "if ( _ot_cap 870 bash -c 'pytest -q' ); then" in test_sh  # capped under the 900 s verifier
    assert "timeout -k 10" in test_sh
    assert not (out / "controls.json").exists()


def test_materialize_refuses_a_task_whose_repo_is_gone(tmp_path):
    r, c = _repo(tmp_path, {"m.py": ""})
    t = _task(tmp_path, r, c)
    (t / "task.toml").write_text((t / "task.toml").read_text().replace(str(r), str(tmp_path / "gone")))
    with pytest.raises(harbor.HarborError, match="not on this machine"):
        harbor.materialize(t, tmp_path / "run")


def test_harbor_results_become_trials(tmp_path):
    job = tmp_path / "job"
    for name, reward, exc in (("t1__a", 1.0, None), ("t2__b", 0.0, None), ("t3__c", None, {"exception_type": "Boom"})):
        d = job / name
        d.mkdir(parents=True)
        (d / "result.json").write_text(json.dumps({
            "task_name": name.split("__")[0], "verifier_result": {"rewards": {"reward": reward}} if reward is not None else None,
            "exception_info": exc, "agent_result": {"n_input_tokens": 10, "n_output_tokens": 5, "cost_usd": None},
            "agent_execution": {"started_at": "2026-12-03T10:00:00+00:00", "finished_at": "2026-12-03T10:00:30+00:00"}}))
    trials = harbor.read_job(job)
    assert [(t.task_id, t.passed) for t in trials] == [("t1", True), ("t2", False), ("t3", False)]
    assert trials[0].seconds == 30.0 and trials[2].error == "Boom" and trials[0].tokens_in == 10


def test_an_unknown_environment_is_refused(tmp_path):
    with pytest.raises(harbor.HarborError, match="unknown environment"):
        harbor.run([], env="mars", work=tmp_path)


ATIF = {"schema_version": "ATIF-v1.7", "steps": [
    {"step_id": 1, "source": "user", "message": "These tests fail: tests/test_a.py"},
    {"step_id": 2, "source": "agent", "message": "Looking.", "tool_calls": [
        {"tool_call_id": "call_0", "function_name": "bash", "arguments": {"command": "pytest -q"}},
        {"tool_call_id": "call_1", "function_name": "edit", "arguments": {"path": "a.py", "edits": [
            {"oldText": "x - 1", "newText": "x + 1"}]}}],
     "observation": {"results": [{"source_call_id": "call_0", "content": "1 failed"},
                                 {"source_call_id": "call_1", "content": "Successfully replaced 1 block(s) in a.py."}]}},
    {"step_id": 3, "source": "agent", "message": "Fixed the sign."}]}


def test_a_pi_trajectory_becomes_an_example_in_pis_own_format():
    ex = harbor.atif_example(ATIF)
    assert ex["scaffold"] == "pi" and [m["role"] for m in ex["messages"]] == [
        "system", "user", "assistant", "tool", "tool", "assistant"]
    assert ex["messages"][1] == {"role": "user", "content": [{"type": "text", "text": "These tests fail: tests/test_a.py"}]}
    assert ex["messages"][2]["tool_calls"][1]["function"]["arguments"] == \
        '{"path":"a.py","edits":[{"oldText":"x - 1","newText":"x + 1"}]}'
    assert harbor.atif_example({"steps": [{"source": "user", "message": "hi"}]}) is None  # nothing done


def test_pi_attempts_are_saved_and_train_in_pis_format(tmp_path, monkeypatch):
    from opentrain.data.tasks import Controls, Store
    from opentrain.evals.sample import container_url, load_attempts, sample_harbor
    from opentrain.kernel.plugs import Endpoint
    from opentrain.recipes.data.sft import example

    assert container_url("http://localhost:8000/v1", "docker") == "http://host.docker.internal:8000/v1"
    assert container_url("http://127.0.0.1:8000/v1", "modal") == "http://127.0.0.1:8000/v1"
    r, c = _repo(tmp_path, {"m.py": ""})
    state = tmp_path / ".opentrain"
    state.mkdir()
    t = _task(tmp_path, r, c)
    (t / "solution").mkdir()
    task = Store(state).add(t, Controls(reference=True, noop=False))
    trial_dir = tmp_path / "trial"
    (trial_dir / "agent").mkdir(parents=True)
    (trial_dir / "agent" / "trajectory.json").write_text(json.dumps(ATIF))
    seen = {}

    def fake_run(folders, **kw):
        seen.update(kw)
        return harbor.Run(trials=[harbor.Trial("t1", 1.0, 12.0, trial_dir=trial_dir, tokens_in=50, tokens_out=9)])

    monkeypatch.setattr(harbor, "run", fake_run)
    sample_harbor([task], Endpoint("http://localhost:9/v1", "qwen"), 1, state, where="docker", name="base")
    assert seen["agent"] == "pi" and seen["base_url"] == "http://host.docker.internal:9/v1" and seen["api_key_env"]
    (a,) = load_attempts(state)
    assert a.passed and a.settings["scaffold"] == "pi" and a.tokens_in == 50
    ex, why = example(a, task.instruction)
    assert why is None and ex["scaffold"] == "pi" and ex["messages"][1]["content"][0]["text"] == "fix it"


def test_sealed_scoring_in_containers_keeps_numbers_and_private_transcripts(tmp_path, monkeypatch):
    from opentrain.data.tasks import Controls, HeldoutStore
    from opentrain.evals.evaluator import Evaluator
    from opentrain.kernel.plugs import Endpoint

    r, c = _repo(tmp_path, {"m.py": ""})
    state = tmp_path / ".opentrain"
    state.mkdir()
    t = _task(tmp_path, r, c)
    (t / "solution").mkdir()
    HeldoutStore(state).add(t, Controls(reference=True, noop=False))
    seen = {}

    def fake_run(folders, *, work, **kw):
        seen["work"] = work
        (work / "trials" / "t1__x" / "agent").mkdir(parents=True)
        (work / "trials" / "t1__x" / "agent" / "trajectory.json").write_text("{}")  # a sealed transcript
        return harbor.Run(trials=[harbor.Trial("t1", 1.0, 7.5, tokens_in=3, tokens_out=2)])

    monkeypatch.setattr(harbor, "run", fake_run)
    monkeypatch.setattr(harbor, "prove", lambda folders, **kw: {f.name: harbor.Proof(True, False) for f in folders})

    class Runner:
        name = "base"
        endpoint = Endpoint("http://localhost:9/v1", "qwen")

    scores = Evaluator(state, 4, where="docker")._score_all(Runner())
    assert [(s.task_id, s.passed, s.seconds, s.tokens) for s in scores] == [("t1", True, 7.5, 5)]
    assert seen["work"].parent == HeldoutStore(state).root and seen["work"].exists()
    assert seen["work"].stat().st_mode & 0o077 == 0


def test_a_trial_the_endpoint_or_box_failed_is_ungraded_never_a_zero():
    own = harbor.Trial("t", 0.0, error="timed out", error_type="AgentTimeoutError")
    refused = harbor.Trial("t", 0.0, error="HTTP 403: error code: 1010", error_type="ApiError")
    rate = harbor.Trial("t", None, error="429", error_type="ApiRateLimitError")
    box = harbor.Trial("t", None, error="build failed", error_type="SandboxBuildFailedError")
    assert own.graded and own.end_reason() == "timed_out"  # the model ran out of time: a real fail
    assert not refused.graded and refused.end_reason() == "model_error"
    assert not rate.graded and not box.graded and box.end_reason() == "environment"
    assert harbor.Trial("t", 1.0).graded and not harbor.Trial("t", None).graded  # no verdict: no grade


def test_harbor_times_out_by_task_count_and_keeps_the_trials_that_finished(tmp_path, monkeypatch):
    assert harbor.job_timeout(31, 6) == harbor.BUILD_SECONDS + 6 * harbor.PER_TRIAL_SECONDS
    assert harbor.job_timeout(3, 8) == harbor.BUILD_SECONDS + harbor.PER_TRIAL_SECONDS
    monkeypatch.setattr(harbor.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(harbor, "materialize", lambda f, root: root / Path(f).name)
    seen = {}

    def slow(cmd, work, limit, **kw):
        seen["timeout"] = limit
        out = Path(cmd[cmd.index("-o") + 1]) / "trials" / "t1__x"
        out.mkdir(parents=True)
        (out / "result.json").write_text(json.dumps({"task_name": "t1", "verifier_result": {"rewards": {"reward": 1.0}}}))
        return -1, "harbor: stopped after timeout; keeping completed trials"

    monkeypatch.setattr(harbor, "_execute", slow)
    res = harbor.run([tmp_path / "t1", tmp_path / "t2"], env="docker", work=tmp_path / "w", concurrent=1)
    assert seen["timeout"] == harbor.job_timeout(2, 1)
    assert [t.task_id for t in res.trials] == ["t1"] and "stopped after" in res.log  # t2 missing, not failed


def test_sealed_scoring_leaves_out_tasks_the_endpoint_refused(tmp_path, monkeypatch):
    from opentrain.data.tasks import Controls, HeldoutStore
    from opentrain.evals.evaluator import Evaluator, summarise
    from opentrain.evals.gate import Score, decide
    from opentrain.kernel.plugs import Endpoint

    r, c = _repo(tmp_path, {"m.py": ""})
    state = tmp_path / ".opentrain"
    state.mkdir()
    for name in ("t1", "t2", "t3"):
        t = _task(tmp_path, r, c, name)
        (t / "solution").mkdir()
        HeldoutStore(state).add(t, Controls(reference=True, noop=False))

    def fake_run(folders, *, work, **kw):
        return harbor.Run(trials=[harbor.Trial("t1", 1.0, 5.0), harbor.Trial("t2", 0.0, 5.0),
                                  harbor.Trial("t3", 0.0, 1.0, error="HTTP 403", error_type="ApiError")])

    monkeypatch.setattr(harbor, "run", fake_run)
    monkeypatch.setattr(harbor, "prove", lambda folders, **kw: {f.name: harbor.Proof(True, False) for f in folders})

    class Runner:
        name = "base"
        endpoint = Endpoint("http://localhost:9/v1", "qwen")

    scores = Evaluator(state, 4, where="docker")._score_all(Runner())
    assert [(s.task_id, s.passed, s.graded) for s in scores] == [("t1", True, True), ("t2", False, True),
                                                                   ("t3", False, False)]
    s = summarise(scores)
    assert (s["tasks"], s["passed"], s["pass_rate"], s["ungraded"]) == (2, 1, 0.5, 1)
    cand = [Score("t1", True), Score("t2", True), Score("t3", True)]
    d = decide(scores, cand, "quality")
    assert d.summary["ungraded"] == 1 and d.fixed == ["t2"] and d.summary["tasks"] == 2  # t3 on neither side


@pytest.mark.parametrize("override,expected", [({}, "65536"), ({"context_window": "32768"}, "32768")])
def test_pi_receives_tinker_context_limit(tmp_path, monkeypatch, override, expected):
    commands = []
    monkeypatch.setattr(harbor.shutil, "which", lambda _: "/usr/bin/tool")
    def fake_run(args, *rest, **kwargs):
        commands.append(args)
        return 0, ""
    monkeypatch.setattr(harbor, "_execute", fake_run)
    harbor.run([], work=tmp_path, model="thinkingmachines/Inkling-2-Mini:peft:65536:free",
               agent_kwargs=override)
    assert f"context_window={expected}" in commands[0]


def _pi_trial(job, name, reward, last_stop):
    import json as _json

    t = job / name
    (t / "agent" / "pi" / "sessions").mkdir(parents=True)
    (t / "result.json").write_text(_json.dumps({"task_name": name, "verifier_result": {"rewards": {"reward": reward}}}))
    lines = [{"type": "message", "message": {"role": "assistant", "stopReason": "toolUse"}},
             {"type": "message", "message": {"role": "assistant", "stopReason": last_stop,
                                             "errorMessage": "400: This model's maximum context length is 32768 tokens"}}]
    (t / "agent" / "pi" / "sessions" / "s.jsonl").write_text("\n".join(_json.dumps(x) for x in lines) + "\n")


def test_an_endpoint_refusal_is_never_a_model_failure(tmp_path):
    """Dec 8: vLLM refused pi's turns (context length); pi exited normally, the verifier scored 0 and the
    attempt counted as the model failing the task."""
    from opentrain.evals import harbor

    _pi_trial(tmp_path, "refused", 0.0, "error")
    _pi_trial(tmp_path, "solved", 1.0, "error")  # it passed before the refusal: a pass is a pass
    _pi_trial(tmp_path, "failed", 0.0, "stop")
    by = {t.task_id: t for t in harbor.read_job(tmp_path)}
    assert by["refused"].end_reason() == "model_error" and not by["refused"].graded
    assert "maximum context length" in by["refused"].error
    assert by["solved"].passed and by["solved"].error is None
    assert by["failed"].graded and not by["failed"].passed and by["failed"].error is None


def test_a_task_script_that_caps_its_own_tests_is_not_capped_again():
    """Tasks written since Dec 10 run ``limit bash -c '<cmd>'`` themselves. Wrapping the command again put a
    shell function inside that quoted string, so the reference answer itself scored 0 on every task."""
    cmd = ".venv/bin/python -m pytest -q tests/test_a.py"
    text = ("#!/usr/bin/env bash\nset -u\n"
            "limit() { if command -v timeout >/dev/null 2>&1; then timeout -k 10 840 \"$@\"; else \"$@\"; fi; }\n"
            f"if limit bash -c '{cmd}'; then echo 1 > r; else echo 0 > r; fi\n")
    out = harbor._container_test_sh(text, {"test_command": cmd, "repo": "/Users/me/repo"})
    assert "_ot_cap" not in out
    assert f"limit bash -c '{cmd}'" in out


def test_the_reaper_and_job_timeout_follow_a_raised_agent_cap(tmp_path, monkeypatch):
    """eval_agent_seconds=2400 raises the agent cap in the run's copy; no box is removed before agent + tests."""
    monkeypatch.setenv("OPENTRAIN_EVAL_AGENT_SECONDS", "2400")
    monkeypatch.setattr(harbor.shutil, "which", lambda name: "/usr/bin/" + name)

    def copy(f, root):
        d = root / Path(f).name
        d.mkdir(parents=True)
        (d / "task.toml").write_text("[agent]\ntimeout_sec = 900.0\n\n[verifier]\ntimeout_sec = 600.0\n")
        harbor._set_agent_seconds(d)
        return d

    monkeypatch.setattr(harbor, "materialize", copy)
    seen = {}

    def fake(cmd, work, limit, **kw):
        seen.update(limit=limit, per_trial=kw["per_trial"])
        return 0, ""

    monkeypatch.setattr(harbor, "_execute", fake)
    harbor.run([tmp_path / "t1"], env="docker", work=tmp_path / "w", concurrent=1)
    assert seen["per_trial"] == 2400 + 600 + harbor.OVERDUE_GRACE
    assert seen["limit"] == harbor.job_timeout(1, 1, 2400 + 600)


def test_cloud_environment_gets_its_harbor_extra(monkeypatch):
    from opentrain.evals import harbor

    monkeypatch.setattr(harbor, "HARBOR", "harbor==0.27.0")
    assert "harbor==0.27.0" in harbor._harbor("run")
    assert "harbor[modal]==0.27.0" in harbor._harbor("run", env="modal")
    monkeypatch.setattr(harbor, "HARBOR", "harbor[cloud]==0.27.0")
    assert "harbor[cloud]==0.27.0" in harbor._harbor("run", env="modal")
