"""A Harbor run that is cancelled or hits its time cap removes its own task containers. Docker runs them,
not Harbor's process, so killing Harbor alone left them running: the agent inside kept calling the model,
and a GPU stayed awake and billed for a job that said it was cancelled."""

from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path

import pytest

from opentrain.evals import harbor
from opentrain.kernel import progress


class _Docker:
    """``docker ps`` lists three containers, two of them this job's; ``docker rm -f`` is recorded."""

    def __init__(self, job: Path, other: Path):
        self.rows = [
            ("c1", "bandits-gen-a__x__env-main-1", job / "tasks" / "bandits-gen-a" / "environment"),
            ("c2", "bandits-gen-b__y__env-main-1", job / "tasks" / "bandits-gen-b" / "environment"),
            ("c3", "someone-else", other / "tasks" / "t" / "environment"),
        ]
        self.removed: list[str] = []

    def __call__(self, cmd, **kw):
        if cmd[:2] == ["docker", "ps"]:
            out = "\n".join(f"{cid}\t{name}\t{wd}" for cid, name, wd in self.rows) + "\nc4\tno-compose\t\n"
            return subprocess.CompletedProcess(cmd, 0, out, "")
        if cmd[:3] == ["docker", "rm", "-f"]:
            self.removed += cmd[3:]
            return subprocess.CompletedProcess(cmd, 0, "", "")
        raise AssertionError(cmd)


def test_only_this_jobs_containers_are_removed(tmp_path, monkeypatch):
    job, other = tmp_path / "ot-1", tmp_path / "ot-10"  # a sibling whose name starts the same
    docker = _Docker(job, other)
    monkeypatch.setattr(harbor.subprocess, "run", docker)
    assert harbor.stop_job_containers(job) == ["bandits-gen-a__x__env-main-1", "bandits-gen-b__y__env-main-1"]
    assert docker.removed == ["c1", "c2"]


def test_no_docker_is_not_an_error(tmp_path, monkeypatch):
    def missing(cmd, **kw):
        raise FileNotFoundError("docker")

    monkeypatch.setattr(harbor.subprocess, "run", missing)
    assert harbor.stop_job_containers(tmp_path) == []


def test_a_cancelled_run_removes_its_containers(tmp_path, monkeypatch):
    seen: list[Path] = []
    monkeypatch.setattr(harbor, "stop_job_containers", lambda d: seen.append(d) or ["left-1"])
    monkeypatch.setattr(harbor, "_stream_command", lambda c: c)
    stop = threading.Event()
    threading.Timer(0.3, stop.set).start()
    lines: list[str] = []
    trials = tmp_path / "ot-1" / "trials"
    with progress.reporting(lines.append, stop.is_set), pytest.raises(progress.Cancelled):
        harbor._execute([sys.executable, "-c", "import time; time.sleep(30)"], tmp_path, 60, trials_dir=trials)
    assert seen == [tmp_path / "ot-1"]
    assert any("removed 1 task container" in ln for ln in lines)
