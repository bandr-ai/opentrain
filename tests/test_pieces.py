"""Repair pieces: a generated-bug task cut into find-the-file, find-the-function and fix, each scored exactly."""

from __future__ import annotations

import json
import random
import subprocess
from pathlib import Path

import pytest

from opentrain.data import pieces
from opentrain.data.pieces_reward import reward
from opentrain.recipes.backends import algorithm

CLEAN = '''def total(xs):
    out = 0
    for x in xs:
        out += x
    return out


def biggest(xs):
    return max(xs)
'''
BUGGY = CLEAN.replace("    return out\n", "    return None\n")
TEST = '''from pkg.calc import total


def test_total():
    assert total([1, 2]) == 3
'''


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout


def _diff(path: str, a: str, b: str) -> str:
    import difflib
    return "".join(difflib.unified_diff(a.splitlines(keepends=True), b.splitlines(keepends=True),
                                        f"a/{path}", f"b/{path}"))


@pytest.fixture
def project(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "pkg" / "__init__.py").write_text("")
    (repo / "pkg" / "calc.py").write_text(CLEAN)
    (repo / "pkg" / "other.py").write_text("def nothing():\n    pass\n")
    (repo / "tests" / "test_calc.py").write_text(TEST)
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "init")
    commit = _git(repo, "rev-parse", "HEAD").strip()
    state = tmp_path / "state"
    for side, tid in (("tasks", "repo-gen-1"), ("heldout", "repo-gen-2")):
        folder = state / side / tid
        (folder / "environment").mkdir(parents=True)
        (folder / "environment" / "start.patch").write_text(_diff("pkg/calc.py", CLEAN, BUGGY))
        test = "test_total" if side == "tasks" else "test_other"
        (folder / "instruction.md").write_text(f"These tests fail and should pass.\n\n- tests/test_calc.py::{test}\n")
        (folder / "meta.json").write_text(json.dumps({"source": "generated", "tier": "easy", "file": "pkg/calc.py",
                                                      "files": ["pkg/calc.py"], "function": "total",
                                                      "functions": ["total"] if side == "tasks" else ["biggest"]}))
        if side == "heldout":  # a different function: the training task does not share its answer
            (folder / "meta.json").write_text(json.dumps({"source": "generated", "tier": "easy", "file": "pkg/other.py",
                                                          "files": ["pkg/other.py"], "function": "nothing"}))
        (folder / "task.toml").write_text(
            '[opentrain]\n'
            f'task_id = "{tid}"\nrepo = "{repo}"\nbase_commit = "{commit}"\nreference_commit = "{commit}"\n'
            'test_command = "python -m pytest -q tests/test_calc.py"\nstart_patch = "environment/start.patch"\n')
    return state


def test_a_generated_task_becomes_three_pieces_with_exact_answer_keys(project: Path):
    rows, why = pieces.pieces(project / "tasks" / "repo-gen-1")
    assert why == ""
    by = {r["stage"]: r for r in rows}
    assert set(by) == {"file", "function", "fix"}
    assert "pkg/calc.py" in by["file"]["prompt"] and "pkg/other.py" in by["file"]["prompt"]
    assert "tests/test_calc.py" not in by["file"]["prompt"].split("source files:")[1]  # tests are not candidates
    assert "def test_total" in by["file"]["prompt"]  # the failing test's code is shown
    assert "return None" in by["function"]["prompt"]  # the file as it is, bug included
    fix = json.loads(by["fix"]["answer"])
    assert "return None" in fix["buggy"] and "return out" in fix["clean"] and "biggest" not in fix["buggy"]


def test_the_reward_scores_right_answers_and_refuses_guesses(project: Path):
    by = {r["stage"]: r for r in pieces.pieces(project / "tasks" / "repo-gen-1")[0]}
    f, fn, fx = by["file"], by["function"], by["fix"]
    assert reward(f["prompt"], "pkg/calc.py", f["answer"])[0] == 1.0
    assert reward(f["prompt"], "<think>hm</think>\nThe file:\n`pkg/calc.py`", f["answer"])[0] == 1.0
    assert reward(f["prompt"], "pkg/other.py", f["answer"])[0] == 0.0
    assert reward(f["prompt"], "pkg/calc.py\nsrc/never_shown.py", f["answer"]) == \
        (0.0, "named something the prompt never showed: src/never_shown.py")
    two = reward(f["prompt"], "pkg/calc.py\npkg/other.py", f["answer"])[0]
    assert 0.5 < two < 1.0  # recall-weighted: naming an extra file costs a little, missing the file costs all
    assert reward(fn["prompt"], "total", fn["answer"])[0] == 1.0
    assert reward(fn["prompt"], "biggest", fn["answer"])[0] == 0.0
    assert reward(fn["prompt"], "made_up", fn["answer"])[0] == 0.0
    good = {"path": "pkg/calc.py", "edits": [{"oldText": "    return None", "newText": "    return out"}]}
    assert reward(fx["prompt"], json.dumps(good), fx["answer"]) == (1.0, "fixed")
    assert reward(fx["prompt"], f"```json\n{json.dumps(good)}\n```", fx["answer"])[0] == 1.0
    wrong = {"path": "pkg/calc.py", "edits": [{"oldText": "    return None", "newText": "    return 0"}]}
    assert reward(fx["prompt"], json.dumps(wrong), fx["answer"])[0] == 0.0
    vague = {"path": "pkg/calc.py", "edits": [{"oldText": "out", "newText": "out"}]}
    assert reward(fx["prompt"], json.dumps(vague), fx["answer"])[1].startswith("oldText found")
    assert reward(fx["prompt"], "I fixed it.", fx["answer"])[0] == 0.0


def test_training_and_held_out_tasks_stay_apart_and_shared_answers_are_left_out(project: Path):
    got = pieces.collect(project)
    assert {r["task"] for r in got["train"]} == {"repo-gen-1"}
    assert {r["task"] for r in got["heldout"]} == {"repo-gen-2"}
    # a training task whose file and function a held-out task also has is not trained on
    meta = project / "tasks" / "repo-gen-1" / "meta.json"
    m = json.loads(meta.read_text())
    meta.write_text(json.dumps({**m, "file": "pkg/other.py", "function": "nothing"}))
    got = pieces.collect(project)
    assert got["train"] == [] and "held-out" in got["skipped"]["repo-gen-1"]


def test_build_writes_the_dataset_with_its_reward_and_seals_the_held_out_pieces(project: Path):
    from opentrain.data.datasets import Datasets

    out = pieces.build(project)
    ds = Datasets(project)
    assert out["added"] == {"train": 3, "heldout": 2}  # held out: file and function (its bug is not in nothing())
    assert {json.loads(r["messages"][-1]["content"])["stage"] for r in ds.rows("pieces")} == {"file", "function", "fix"}
    assert all(r["messages"][0]["role"] == "system" for r in ds.rows("pieces"))
    g = ds.meta("pieces")["grader"]
    assert g["type"] == "python" and "def reward" in g["source"]
    assert {r["id"].rsplit("-", 1)[0] for r in ds.heldout_rows("pieces")} == {"repo-gen-2"}


def test_a_long_file_is_shown_as_its_signatures():
    src = "class A:\n    def run(self, x):\n        return x\n\n\ndef helper(y):\n    '''doc'''\n    return y\n"
    sk = pieces.skeleton(src)
    assert "def run(self, x):" in sk and "def helper(y):" in sk and "return" not in sk


def test_stages_run_in_order_and_shrink_together_to_the_budget():
    assert algorithm.schedule([["file", 2], ["fix", 1]], 10) == ["file", "file", "fix"]
    assert algorithm.schedule([["file", 6], ["function", 4], ["fix", 4]], 7) == \
        ["file"] * 3 + ["function"] * 2 + ["fix"] * 2
    assert algorithm.schedule([["file", 10], ["fix", 1]], 3)[-1] == "fix"  # a later stage is never dropped


class Pol:
    def __init__(self):
        self.s = {**algorithm.DEFAULTS["rl"], "steps": 4, "prompts_per_step": 2, "samples": 2,
                  "stages": [["file", 2], ["fix", 2]]}
        self.spec = {"learning_rate": 1e-4}
        self.seen = []

    def stop(self):
        return False

    def sample(self, prompts, n, temperature, max_new):
        self.seen.append(prompts)
        return [[[1], [2]] for _ in prompts]

    def decode(self, ids):
        return "good" if ids == [1] else "bad"

    def set_lr(self, lr):
        pass

    def step(self, seqs, advs):
        return 0.0


def test_rl_trains_one_stage_at_a_time_in_the_order_given():
    pol, events = Pol(), []
    items = [{"p": [10 + i], "text": "q", "reference": json.dumps({"stage": st})}
             for i, st in enumerate(["file", "file", "fix", "fix", "function"])]
    out = algorithm.run("rl", pol, items, events.append, lambda p, a, r: float(a == "good"), random.Random(0), 0.0)
    stages = [e["stage"] for e in events if e["event"] == "step"]
    assert stages == ["file", "file", "fix", "fix"]
    assert out["stages"] == [["file", 2], ["fix", 2]]
    file_ids, fix_ids = {10, 11}, {12, 13}
    assert all({p[0] for p in batch} <= file_ids for batch in pol.seen[:2])
    assert all({p[0] for p in batch} <= fix_ids for batch in pol.seen[2:])


def test_rl_refuses_a_stage_with_no_rows():
    pol = Pol()
    pol.s["stages"] = [["file", 1], ["patch", 1]]
    with pytest.raises(ValueError, match="no training rows for stage patch"):
        algorithm.run("rl", pol, [{"p": [1], "text": "q", "reference": json.dumps({"stage": "file"})}],
                      lambda e: None, lambda p, a, r: 1.0, random.Random(0), 0.0)


def test_the_reward_passes_the_graders_controls_so_the_dataset_eval_starts(project: Path):
    """An eval refuses a grader that fails a row's own reference or passes an empty or another row's answer."""
    from opentrain.data.datasets import Datasets, prompt_text, reference_of
    from opentrain.evals.graders import controls

    pieces.build(project)
    rows = Datasets(project).rows("pieces")
    cases = [(r["id"], prompt_text(r), reference_of(r)) for r in rows]
    assert controls(pieces.grader(), cases) == []


def test_the_eval_pick_writes_the_pieces_dataset(project: Path):
    from opentrain.data.datasets import Datasets
    from opentrain.kernel.tools.train import _pieces_after_pick

    out = _pieces_after_pick(project)
    assert out["dataset"] == "pieces" and out["train"] == {"file": 1, "function": 1, "fix": 1}
    counts = Datasets(project).meta("pieces")["counts"]
    assert (counts["train"], counts["heldout"]) == (3, 2)
    assert "error" in _pieces_after_pick(project / "no-tasks-here")  # reported, the pick is not undone
