"""Public coding task environments become training tasks: proved in their own container, never sealed."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from opentrain.data import hub
from opentrain.data.tasks import HeldoutStore, Store, is_public_task, split_store, task_source
from opentrain.evals import harbor
from opentrain.kernel.tool import ToolError
from opentrain.kernel.tools import train


def _task(root, name, repo="acme/api", lang="go", solution=True):
    d = root / name
    (d / "environment").mkdir(parents=True)
    (d / "tests").mkdir()
    (d / "task.toml").write_text(f'version = "1.0"\n\n[metadata]\nrepository = "{repo}"\ncategory = "debugging"\n'
                                 f'tags = ["{lang}"]\n\n[verifier]\ntimeout_sec = 600.0\n\n[agent]\ntimeout_sec = 600.0\n')
    (d / "instruction.md").write_text(f"# Fix the {lang} parser in {repo}\n\nIt drops the last token.")
    (d / "environment" / "Dockerfile").write_text(f"FROM example/{repo.replace('/', '_')}:latest\n")
    (d / "tests" / "test.sh").write_text("#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n")
    if solution:
        (d / "solution").mkdir()
        (d / "solution" / "solve.sh").write_text("#!/bin/bash\ntrue\n")
    return d


@pytest.fixture
def world(tmp_path, monkeypatch):
    src = tmp_path / "public" / "gen"
    for i in range(3):
        _task(src, f"api-{i}")
    _task(src, "web-0", repo="acme/web", lang="typescript")
    _task(src, "nosol", repo="acme/cli", solution=False)
    state = tmp_path / "state"
    ran = []

    class Jobs:
        def start_local(self, sid, kind, title, fn, run_id=None, summarize=None):
            out = fn(SimpleNamespace(job_id="j1", progress=lambda *a: None))
            ran.append((out, summarize(out)))
            return {"id": "j1"}

    ctx = SimpleNamespace(project=SimpleNamespace(state=state, services={"jobs": Jobs()}), session_id="c1")
    monkeypatch.setattr(train, "_sft_ready_alongside", lambda c: "")
    proved = []

    def prove(folders, *, env, work, concurrent=4, sealed=False):
        proved.append((env, [f.name for f in folders]))
        for f in folders:  # what Harbor would build: the task as published
            m = harbor.materialize(f, work / "m")
            assert (m / "environment" / "Dockerfile").read_text().startswith("FROM example/")
        return {f.name: harbor.Proof(reference=True, noop=("api-2" in f.name)) for f in folders}

    monkeypatch.setattr(harbor, "prove", prove)
    return SimpleNamespace(ctx=ctx, src=src, state=state, ran=ran, proved=proved)


def test_a_preview_shows_what_fits_the_persons_work_for_free(world):
    p = train.tasks_import(world.ctx, dataset=str(world.src), match="go", preview=True)
    assert p["tasks"] == 5 and p["matching"] == 4 and p["provable"] == 3  # the one with no solution cannot be proved
    assert p["repos"] == {"acme/api": 3, "acme/cli": 1} and world.proved == []
    assert train.tasks_import(world.ctx, dataset=str(world.src), match="typescript", preview=True)["matching"] == 1


def test_only_proved_public_tasks_become_training_tasks_and_none_is_ever_sealed(world):
    train.tasks_import(world.ctx, dataset=str(world.src), match="go", where="docker")
    out, said = world.ran[-1]
    assert world.proved[0][0] == "docker" and out["kept"] == 2 and out["tried"] == 4
    why = {r["task"]: r.get("why", "") for r in out["tasks"] if not r["kept"]}
    assert "no solution/" in why["nosol"] and "doing nothing passes" in why["gen--api-2"]
    store = Store(world.state)
    assert store.ids() == ["gen--api-0", "gen--api-1"]
    t = store.get("gen--api-0")
    assert is_public_task(t) and task_source(t) == "public" and t.repo == f"hub:{world.src}"
    split_store(world.state, 0.5)
    assert HeldoutStore(world.state).ids() == []  # their eval is their own work
    assert "2 of 4 public tasks" in said and "never sealed" in said


def test_public_tasks_run_only_where_their_container_can(world, monkeypatch):
    with pytest.raises(ToolError, match="their own published containers"):
        train.tasks_import(world.ctx, dataset=str(world.src), where="local")
    with pytest.raises(ToolError, match="none of"):
        train.tasks_import(world.ctx, dataset=str(world.src), match="cobol", where="docker")
    with pytest.raises(ToolError, match="holds no Harbor tasks"):
        train.tasks_import(world.ctx, dataset=str(world.src / "api-0" / "tests"), preview=True)


def test_a_registry_dataset_is_downloaded_with_harbor(tmp_path, monkeypatch):
    seen = []

    def run(cmd, **kw):
        seen.append(cmd)
        _task(tmp_path / "dl" / "swesmith", "t1")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("subprocess.run", run)
    out = hub.download("swesmith@1.0", tmp_path / "dl")
    assert seen[0][seen[0].index("datasets"):] == ["datasets", "download", "swesmith@1.0", "-o", str(tmp_path / "dl"),
                                                   "--overwrite"]
    assert [f.name for f in hub.task_folders(out)] == ["t1"]
