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


SWE_ROW = {"instance_id": "acme__api-7", "repo": "acme/api", "problem_statement": "Parsing drops the last token.",
           "patch": "diff --git a/p.py b/p.py\n--- a/p.py\n+++ b/p.py\n@@ -1 +1 @@\n-x\n+y\n",
           "test_patch": "diff --git a/t.py b/t.py\n--- a/t.py\n+++ b/t.py\n@@ -1 +1 @@\n-a\n+b\n",
           "FAIL_TO_PASS": '["t.py::test_last"]', "PASS_TO_PASS": ["t.py::test_first"],
           "docker_image": "example/acme_api:7"}


def test_rows_in_the_swe_bench_layout_become_tasks_without_a_mapping(tmp_path):
    folders, bad, used = hub.rows_to_folders([SWE_ROW, {**SWE_ROW, "instance_id": "x", "docker_image": ""}],
                                             None, tmp_path, "acme/rows")
    assert [f.name for f in folders] == ["acme__api-7"] and bad[0]["why"].endswith("no image")
    t = folders[0]
    assert (t / "environment" / "Dockerfile").read_text().startswith("FROM example/acme_api:7\nWORKDIR /testbed")
    assert "git apply --whitespace=nowarn /solution/reference.diff" in (t / "solution" / "solve.sh").read_text()
    test_sh = (t / "tests" / "test.sh").read_text()
    assert "git apply --whitespace=nowarn /tests/test.patch" in test_sh and "pytest" in test_sh
    assert (t / "tests" / "tests.txt").read_text().split() == ["t.py::test_last", "t.py::test_first"]
    assert hub.describe(t)["metadata"]["repository"] == "acme/api" and used["image"] == "docker_image"


def test_a_mapping_names_columns_templates_and_commands(tmp_path):
    row = {"key": "a__b-1", "text": "Fix it.", "diff": SWE_ROW["patch"], "checks": "spec/a_spec.rb", "repo": "a/b"}
    m = {"id": "key", "instruction": "text", "reference": "diff", "image": "reg/{key|replace:__:_1776_|lower}",
         "fail_to_pass": "checks", "test_command": "bundle exec rspec {tests}", "workdir": "/src/{repo}",
         "setup": ["git checkout {key}"]}
    (t,), bad, _ = hub.rows_to_folders([row], m, tmp_path, "rows")
    assert (t / "environment" / "Dockerfile").read_text() == \
        "FROM reg/a_1776_b-1\nWORKDIR /src/a/b\nRUN git checkout a__b-1\n"
    assert 'bundle exec rspec "${TESTS[@]}"' in (t / "tests" / "test.sh").read_text()


def test_a_dataset_whose_columns_say_nothing_is_refused_with_its_columns(tmp_path):
    with pytest.raises(hub.HubError, match="say which columns give id, instruction, image, reference.*columns are a, q"):
        hub.rows_to_folders([{"q": "1+1", "a": "2"}], None, tmp_path, "math")
    with pytest.raises(hub.HubError, match="unknown mapping keys colour"):
        hub.rows_to_folders([SWE_ROW], {"colour": "x"}, tmp_path, "rows")
    (_, ), _, _ = hub.rows_to_folders([SWE_ROW], None, tmp_path, "rows")
    with pytest.raises(hub.HubError, match="not pytest ids"):
        hub.row_task({**SWE_ROW, "FAIL_TO_PASS": ["it parses"]}, hub.mapping_for(list(SWE_ROW), None), tmp_path, "r")


def test_a_hugging_face_dataset_is_previewed_then_proved_like_any_other(world, monkeypatch):
    rows = [SWE_ROW, {**SWE_ROW, "instance_id": "acme__api-8"}, {**SWE_ROW, "instance_id": "acme__api-9",
                                                                  "patch": "not a diff"}]
    monkeypatch.setattr(hub, "hf_rows", lambda ds, **k: rows[:k["limit"]])
    out = train.tasks_import(world.ctx, "acme/swe-rows", source="huggingface", preview=True)
    assert out["source"] == "huggingface" and out["tasks"] == 2 and out["did_not_convert"] == 1
    assert out["mapping"]["reference"] == "patch" and "pytest" in out["examples"][0]["test_command"]
    train.tasks_import(world.ctx, "acme/swe-rows", source="huggingface", where="docker")
    store = Store(world.state)
    assert set(store.ids()) == {hub.task_id("acme/swe-rows", "acme__api-7"), hub.task_id("acme/swe-rows", "acme__api-8")}
    assert all(is_public_task(store.get(i)) for i in store.ids())


def test_task_rows_from_any_table_import_like_hugging_face_ones(world, tmp_path):
    import json

    f = tmp_path / "rows.jsonl"
    f.write_text("".join(json.dumps({**SWE_ROW, "instance_id": f"acme__api-{i}"}) + "\n" for i in (1, 2)))
    out = train.tasks_import(world.ctx, str(f), preview=True)
    assert out["source"] == "rows" and out["tasks"] == 2
    with pytest.raises(ToolError, match="source is harbor"):
        train.tasks_import(world.ctx, str(f), source="ftp")


def test_hf_rows_looks_at_the_splits_once():
    urls = []

    def fetch(url):
        urls.append(url)
        if "/splits?" in url:
            return {"splits": [{"config": "default", "split": "test"}, {"config": "default", "split": "train"}]}
        return {"rows": [{"row": {"id": 1}}], "num_rows_total": 1}

    assert hub.hf_rows("o/d", config=None, split=None, limit=5, fetch=fetch) == [{"id": 1}]
    assert hub.hf_rows("o/d", config=None, split=None, limit=5, where='"id"=1', fetch=fetch) == [{"id": 1}]
    assert sum("/splits?" in u for u in urls) == 2 and all("split=train" in u for u in urls if "/splits?" not in u)
