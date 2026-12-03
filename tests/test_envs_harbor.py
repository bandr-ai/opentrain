"""Tasks as real containers: the environment a repo needs, the Harbor copy of a task, reading Harbor's results."""

from __future__ import annotations

import json
import subprocess
import tarfile
from pathlib import Path

import pytest

from opentrain import envs, harbor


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
    assert df.index("COPY deps/ ./") < df.index("uv sync --frozen --no-install-project") < df.index("ADD repo.tar")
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


def _task(tmp_path: Path, repo: Path, commit: str) -> Path:
    t = tmp_path / "tasks" / "t1"
    (t / "tests").mkdir(parents=True)
    (t / "environment").mkdir()
    (t / "environment" / "Dockerfile").write_text("# Build context: environment/repo/ must hold that snapshot\n")
    (t / "instruction.md").write_text("fix it")
    cmd = f"cd {repo.resolve()} && pytest -q"
    (t / "task.toml").write_text(f'version = "1.0"\n[opentrain]\ntask_id = "t1"\nrepo = "{repo}"\n'
                                 f'base_commit = "{commit}"\ntest_command = "{cmd}"\n')
    (t / "tests" / "test.sh").write_text(f"if ( {cmd} ); then echo 1; fi\n")
    (t / "controls.json").write_text("{}")
    return t


def test_materialize_adds_the_snapshot_and_makes_the_task_self_contained(tmp_path):
    r, c = _repo(tmp_path, {"requirements.txt": "", "m.py": "x = 1\n"})
    out = harbor.materialize(_task(tmp_path, r, c), tmp_path / "run")
    with tarfile.open(out / "environment" / "repo.tar") as tar:
        assert "m.py" in tar.getnames()
    assert "ADD repo.tar" in (out / "environment" / "Dockerfile").read_text()
    assert "if ( pytest -q ); then" in (out / "tests" / "test.sh").read_text()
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
