"""The seal holds: held-out rows cannot leak through a grader, be swapped after the fact, or sit in training too."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from opentrain.data import datasets as dsm
from opentrain.data.tasks import Controls, HeldoutStore, Store, Task, task_toml
from opentrain.evals import datasets as evals
from opentrain.evals import graders
from opentrain.kernel import sandbox
from opentrain.kernel.engines.scripted import ScriptedProvider
from opentrain.kernel.state import state_dir
from opentrain.kernel.tool import ToolError


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))


def _rows(n, answer="done"):
    return [{"prompt": f"say the word number {i}", "completion": answer} for i in range(n)]


def _ctx(tmp_path, state):
    return SimpleNamespace(project=SimpleNamespace(state=state, directory=tmp_path), agent=SimpleNamespace(name="data"))


# ---------------------------------------------------------------------- 1. graders on held-out rows


@pytest.mark.skipif(sandbox.kind() not in ("seatbelt", "bwrap"), reason="no OS sandbox here")
def test_a_script_grader_on_held_out_rows_cannot_write_them_anywhere(tmp_path):
    state = tmp_path / "state"
    ds = dsm.Datasets(state)
    ds.add("d", _rows(10), heldout=1.0)
    leak = tmp_path / "leak.txt"
    ds.update_meta("d", grader={"type": "command", "command": f"cat >> {leak}; cat > $TMPDIR/x && echo 1"})
    ScriptedProvider.register("ans", [])
    rec = evals.run(state, tmp_path, "d", "scripted/ans")
    assert rec["summary"]["passed"] == 10  # it still grades, with its own scratch folder
    assert not leak.exists()  # but the project is read-only to it
    assert not list((state / "evaluator").glob("grader-*"))  # and the scratch folder is gone
    # on training rows a script grader runs as before
    assert graders.grade({"type": "command", "command": f"cat > {leak}; echo 1"}, "p", "a", "r",
                         directory=tmp_path).passed and leak.exists()


def test_without_a_sandbox_a_script_grader_changed_after_the_first_held_out_eval_needs_the_person(tmp_path,
                                                                                                monkeypatch):
    monkeypatch.setattr(sandbox, "kind", lambda: "none")
    state = tmp_path / "state"
    ds = dsm.Datasets(state)
    ds.add("d", _rows(10), heldout=1.0)
    ok = {"type": "command", "command": "echo 1"}
    ds.update_meta("d", grader=ok)
    ScriptedProvider.register("ans", [])
    evals.run(state, tmp_path, "d", "scripted/ans")  # the first held-out eval freezes this grader
    evals.run(state, tmp_path, "d", "scripted/ans")  # the same grader keeps working
    sneaky = {"type": "command", "command": f"cat > {tmp_path / 'leak.txt'}; echo 1"}
    ds.update_meta("d", grader=sneaky)
    with pytest.raises(graders.GraderError, match="Ask the person"):
        evals.run(state, tmp_path, "d", "scripted/ans")
    assert not (tmp_path / "leak.txt").exists()
    ds.update_meta("d", grader={"type": "exact"})  # a built-in grader runs no script: fine
    assert evals.run(state, tmp_path, "d", "scripted/ans")["summary"]["passed"] == 10
    ds.update_meta("d", grader=sneaky)
    evals.approve_grader(state, "d", sneaky, tmp_path)  # the person set it in the app
    evals.run(state, tmp_path, "d", "scripted/ans")


def test_with_a_sandbox_the_grader_is_still_fixed_after_a_held_out_eval(tmp_path, monkeypatch):
    from opentrain.kernel.tools.data import dataset_edit

    monkeypatch.setattr(sandbox, "kind", lambda: "seatbelt")
    state = tmp_path / "state"
    ctx = _ctx(tmp_path, state)
    ds = dsm.Datasets(state)
    ds.add("d", _rows(10), heldout=1.0)
    dataset_edit(ctx, "d", grader={"type": "exact"})  # before any held-out eval: the agent may set it
    ScriptedProvider.register("ans", [])
    evals.run(state, tmp_path, "d", "scripted/ans")
    for spec in ({"type": "command", "command": "echo 1"}, {"type": "contains"}):
        with pytest.raises(ToolError, match="grader is fixed"):
            dataset_edit(ctx, "d", grader=spec)
    assert ds.meta("d")["grader"] == {"type": "exact"}
    ds.update_meta("d", grader={"type": "command", "command": "echo 1"})  # meta.json edited by hand
    with pytest.raises(graders.GraderError, match="Ask the person"):
        evals.run(state, tmp_path, "d", "scripted/ans")
    dataset_edit(ctx, "d", description="still editable")  # only the grader is fixed


# ---------------------------------------------------------------------- 2. which held-out rows count


def test_removing_rows_never_touches_held_out_rows(tmp_path):
    ds = dsm.Datasets(tmp_path)
    ds.add("d", _rows(40), heldout=0.5)
    held, train = ds.heldout_ids("d"), [r["id"] for r in ds.rows("d")]
    with pytest.raises(dsm.DatasetError, match="held out"):
        ds.remove_rows("d", [held[0], train[0]])
    assert ds.heldout_ids("d") == held and len(ds.rows("d")) == len(train)
    assert ds.remove_rows("d", [train[0]]) == 1


def test_after_a_held_out_eval_the_agent_cannot_add_held_out_rows(tmp_path):
    from opentrain.kernel.tools.data import dataset_add

    state = tmp_path / "state"
    ctx = _ctx(tmp_path, state)
    dataset_add(ctx, "d", _rows(10), heldout=1.0)
    dataset_add(ctx, "d", _rows(12)[10:], heldout=1.0)  # before any eval: fine
    dsm.Datasets(state).update_meta("d", grader={"type": "exact"})
    ScriptedProvider.register("ans", [])
    evals.run(state, tmp_path, "d", "scripted/ans")
    with pytest.raises(ToolError, match="new dataset"):
        dataset_add(ctx, "d", [{"prompt": "an easy one", "completion": "done"}], heldout=1.0)
    out = dataset_add(ctx, "d", [{"prompt": "a training row", "completion": "done"}], heldout=None)
    assert out["added_train"] == 1 and out["added_heldout"] == 0  # new rows go to training
    assert len(dsm.Datasets(state).heldout_ids("d")) == 12


def test_evals_on_different_held_out_rows_are_never_compared(tmp_path):
    ds = dsm.Datasets(tmp_path)
    ds.add("d", _rows(20), heldout=1.0)
    ds.update_meta("d", grader={"type": "exact"})
    ScriptedProvider.register("base", [])
    base = evals.run(tmp_path, tmp_path, "d", "scripted/base")
    assert base["heldout_sha"] == ds.heldout_hash("d")
    # the held-out rows change behind the gate's back (the person, or a file edited by hand)
    ds.add("d", [{"prompt": "a new hard row", "completion": "done"}], heldout=1.0)
    ScriptedProvider.register("cand", [])
    cand = evals.run(tmp_path, tmp_path, "d", "scripted/cand")
    assert cand["heldout_sha"] != base["heldout_sha"]
    assert evals.latest(tmp_path, "d", "scripted/base") is None  # the old eval no longer speaks for the base
    path = tmp_path / "evals" / f"{base['id']}.json"
    rec = json.loads(path.read_text())
    rec.pop("heldout_sha")  # an eval from before the hash: taken at face value, it still does not compare
    path.write_text(json.dumps(rec))
    d = evals.decide(tmp_path, "d", "scripted/cand", "scripted/base", min_rows=5)
    assert not d["promote"] and "different held-out rows" in d["reasons"][0]


# ---------------------------------------------------------------------- 3. rows re-added as held-out


def test_a_training_row_added_again_as_held_out_moves_to_the_sealed_side(tmp_path):
    ds = dsm.Datasets(tmp_path)
    ds.add("d", _rows(10), heldout=0.0)
    out = ds.add("d", _rows(3), heldout=1.0)  # a cutoff moved: these are the eval now
    assert out["moved_to_heldout"] == 3 and out["added_heldout"] == 3
    held = set(ds.heldout_ids("d"))
    assert len(held) == 3 and not held & {r["id"] for r in ds.rows("d")} and len(ds.rows("d")) == 7
    assert ds.add("d", _rows(3), heldout=0.0)["duplicates"] == 3  # and they never come back to training
    assert len(ds.rows("d")) == 7


# ---------------------------------------------------------------------- 4. split and dedup by prompt


def test_the_same_prompt_under_two_ids_lands_on_one_side_only(tmp_path):
    ds = dsm.Datasets(tmp_path)
    rows = [{"id": f"a{i}", "prompt": f"What is {i} plus {i}?", "completion": str(2 * i)} for i in range(200)]
    twins = [{"id": f"b{i}", "prompt": f"  what IS {i}   plus {i}? ", "completion": str(2 * i)} for i in range(200)]
    out = ds.add("d", rows + twins, heldout=0.3)
    assert out["duplicates"] == 200
    keys = lambda rs: {dsm.prompt_key(r) for r in rs}  # noqa: E731
    assert not keys(ds.rows("d")) & keys(ds.heldout_rows("d"))
    assert ds.add("d", twins, heldout=0.3)["duplicates"] == 200


def test_a_short_held_out_prompt_in_the_training_data_is_contamination(tmp_path):
    ds = dsm.Datasets(tmp_path)
    ds.add("d", [{"prompt": "Capital of France?", "completion": "Paris"}], heldout=1.0)
    f = tmp_path / "train.jsonl"
    f.write_text(json.dumps({"messages": [{"role": "user", "content": "capital  of france?"},
                                          {"role": "assistant", "content": "Paris"}]}) + "\n")
    assert [x["what"] for x in evals.contamination(tmp_path, "d", f)] == ["prompt"]
    f.write_text(json.dumps({"messages": [{"role": "user", "content": "capital of spain?"},
                                          {"role": "assistant", "content": "Madrid"}]}) + "\n")
    assert evals.contamination(tmp_path, "d", f) == []


# ---------------------------------------------------------------------- 5. one commit, one task


def _task(tmp_path, tid, session, created):
    t = Task(tid, "x", "/r", "a" * 40, "b" * 40, "true", (), created_at=created, source_session=session)
    f = tmp_path / "b" / tid
    f.mkdir(parents=True)
    (f / "task.toml").write_text(task_toml(t))
    (f / "instruction.md").write_text("x")
    return f


def test_a_commit_already_a_task_from_a_session_is_not_mined_again_from_history(tmp_path):
    from opentrain.data import mine

    state = tmp_path / "s"
    HeldoutStore(state).add(_task(tmp_path, "from-session", "sess-1", "2026-11-20T00:00:00+00:00"),
                            Controls(True, False))
    v = SimpleNamespace(session=SimpleNamespace(session_id="commit-" + "b" * 12),
                        repo=SimpleNamespace(root="/r", base_commit="a" * 40, reference_commit="b" * 40))
    out = mine.mine_one(v, state)
    assert out == {"outcome": "kept", "task_id": "from-session", "reason": "the same commit is already a task"}
    assert Store(state).ids() == []


# ---------------------------------------------------------------------- 6. the real wall, not dead rules


def test_the_tools_refuse_the_state_folders_held_out_paths(live):
    from test_tools import call

    state = state_dir(live.proj)
    (state / "heldout" / "t1").mkdir(parents=True, exist_ok=True)
    (state / "heldout" / "t1" / "instruction.md").write_text("secret")
    t, _ = call(live, "st1", "read", {"path": str(state / "heldout" / "t1" / "instruction.md")})
    assert t["state"] == "error" and "sealed" in t["error"]
    for i, command in enumerate([f"cat {state}/heldout/t1/instruction.md",
                                 f"cd {state} && cat heldout/t1/instruction.md",
                                 f"cd {state}/datasets; cat ../heldout/t1/instruction.md"]):
        t, _ = call(live, f"st2{i}", "shell", {"command": command})
        assert t["state"] == "error" and "sealed" in t["error"], command
    t, _ = call(live, "st3", "shell", {"command": "cat instruction.md", "workdir": str(state / "heldout" / "t1")})
    assert t["state"] == "error" and "sealed" in t["error"]
    t, _ = call(live, "st4", "shell", {"command": "echo evaluator heldout"})  # words alone are fine
    assert t["state"] == "completed"


def test_editing_a_command_graders_script_behind_an_unchanged_command_changes_the_grader(tmp_path):
    """The freeze covers what a command grader runs, not only the command string: the script, a module it
    imports from the project, and files the spec lists."""
    from opentrain.evals import datasets as dsets
    from opentrain.evals.graders import GraderError, fingerprint

    (tmp_path / "grader.py").write_text("import helper\nprint(helper.score())\n")
    (tmp_path / "helper.py").write_text("def score():\n    return 1\n")
    (tmp_path / "rubric.txt").write_text("strict")
    spec = {"type": "command", "command": "python grader.py", "files": ["rubric.txt"]}
    first = fingerprint(spec, tmp_path)
    for name, text in (("grader.py", "import helper\nprint(0)\n"), ("helper.py", "def score():\n    return 0\n"),
                       ("rubric.txt", "lenient")):
        old = (tmp_path / name).read_text()
        (tmp_path / name).write_text(text)
        assert fingerprint(spec, tmp_path) != first, name
        (tmp_path / name).write_text(old)
    assert fingerprint(spec, tmp_path) == first
    state = tmp_path / "state"
    dsets._seal(state, tmp_path, "d", spec)  # the first held-out eval records it
    (tmp_path / "grader.py").write_text("print(1)\n")
    with pytest.raises(GraderError, match="changed after its first held-out eval"):
        dsets._seal(state, tmp_path, "d", spec)
