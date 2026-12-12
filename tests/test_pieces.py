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


# ---------------------------------------------------------------- pieces as pi episodes (multi-turn)

from opentrain.recipes.backends import pi_env  # noqa: E402

RESULTS = {"bash_error": "{output}\n\nCommand exited with code {code}", "edit": "Successfully replaced {n} block(s) in {path}.",
           "write": "Successfully wrote to {path}"}
AGENT = {"system": "You are pi.\n<cwd>\n{cwd}\n</cwd>", "tools": [], "results": RESULTS}


def _call(name: str, **args) -> str:
    body = "".join(f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v)}\n</parameter>\n" for k, v in args.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


def _episodes(project: Path) -> tuple[dict, pi_env.Repos]:
    rows, _ = pieces.pieces(project / "tasks" / "repo-gen-1")
    t = pieces.read_task(project / "tasks" / "repo-gen-1")
    packed = {rows[0]["env"]["snap"]: pi_env.pack(pieces.snapshot(t.repo, t.base_commit))}
    return {r["stage"]: {"reference": r["answer"], "env": r["env"]} for r in rows}, pi_env.Repos(packed)


def _run(item: dict, repos: pi_env.Repos, turns: list[str], k: int = 1):
    """Episodes where the 'model' says ``turns`` in order (text in, text out: one id per character)."""
    said = {"n": 0}

    def sample(prompts, n, temperature, max_new):
        t = turns[min(said["n"], len(turns) - 1)]
        said["n"] += 1
        return [[[ord(ch) for ch in t]] for _ in prompts]

    return pi_env.rollouts([item], k, sample=sample, render=lambda m: [ord(ch) for ch in json.dumps(m)],
                           observe=lambda rs: [ord(ch) for ch in "".join(rs)],
                           decode=lambda ids: "".join(map(chr, ids)), repos=repos, agent=AGENT,
                           s={"max_new_tokens": 512, "temperature": 1.0}, limit=10**6)[0]


def test_each_piece_is_a_pi_episode_that_starts_from_the_buggy_repo(project: Path):
    items, repos = _episodes(project)
    env = items["file"]["env"]
    assert env["files"]["pkg/calc.py"] == BUGGY and "These tests fail" in env["instruction"]
    msgs = pi_env.start(AGENT, env, json.loads(items["fix"]["reference"]))
    assert msgs[0]["content"].endswith("/app\n</cwd>")  # the repo is /app, as in the eval's containers
    assert "The bug is in `total` in `pkg/calc.py`." in msgs[1]["content"] and "cannot be run" in msgs[1]["content"]
    assert "do not change" not in msgs[1]["content"]  # no stage asks the model to stop early or not to edit
    root = repos.episode(env)
    assert (Path(root) / "pkg" / "calc.py").read_text() == BUGGY and (Path(root) / "tests" / "test_calc.py").exists()
    repos.close()


def test_finding_the_file_is_scored_on_the_files_the_model_opens(project: Path):
    items, repos = _episodes(project)
    (_, c, m, r), = _run(items["file"], repos, [_call("bash", command="grep -rn 'return None' pkg"),
                                                _call("read", path="/app/pkg/calc.py"), "Found it."])
    assert r == 1.0  # it read the file with the bug (as /app/..., the path pi's containers use)
    text = "".join(map(chr, c))
    assert "pkg/calc.py:5:    return None" in text  # the bash result came back from the repo
    assert 0 < sum(m) < len(m)  # the tool result is context, not trained
    (_, _, _, r), = _run(items["file"], repos, [_call("bash", command="cat tests/test_calc.py pkg/calc.py pkg/other.py"),
                                                "Done."])
    assert 0.5 < r < 1.0  # the right file among two sources opened (the test does not count)
    (_, _, _, r), = _run(items["file"], repos, [_call("read", path="pkg/other.py"), "pkg/other.py"])
    assert r == 0.0
    (_, _, _, r), = _run(items["file"], repos, ["pkg/made_up.py"])
    assert r == 0.0  # a file the repo does not have scores nothing
    edit = [{"oldText": "    return None", "newText": "    return out"}]
    (_, _, _, r), = _run(items["file"], repos, [_call("edit", path="pkg/calc.py", edits=edit), "Fixed."])
    assert r == 1.0  # going on to fix it is what pi should do: never punished
    repos.close()


def test_the_repo_shows_as_app_and_its_scratch_path_never_leaks(project: Path):
    items, repos = _episodes(project)
    (_, c, _, _), = _run(items["file"], repos, [_call("bash", command="pwd && ls /app/pkg"), "ok"])
    text = "".join(map(chr, c))
    assert "/app\n" in text and "calc.py" in text and "pi-env-" not in text


def test_an_episode_never_sees_where_the_other_tries_live(project: Path):
    items, repos = _episodes(project)
    eps = _run(items["fix"], repos, [_call("bash", command='find "$(dirname "$PWD")" -name calc.py'), "ok"], k=2)
    for _, c, _, _ in eps:
        text = "".join(map(chr, c))
        assert "/app/pkg/calc.py" in text  # its own copy, as /app
        assert "pi-env-" not in text and "line(s) outside the repository left out" in text
    repos.close()


def test_find_the_function_after_reading_the_file(project: Path):
    items, repos = _episodes(project)
    (_, c, _, r), = _run(items["function"], repos, [_call("read", path="pkg/calc.py"), "total"])
    assert r == 1.0 and "return None" in "".join(map(chr, c))
    (_, _, _, r), = _run(items["function"], repos, ["biggest"])
    assert r == 0.0
    inside = [{"oldText": "    return None", "newText": "    return out"}]
    (_, _, _, r), = _run(items["function"], repos, [_call("edit", path="pkg/calc.py", edits=inside), "Done."])
    assert r == 1.0  # an edit inside the function with the bug finds it
    elsewhere = [{"oldText": "    return max(xs)", "newText": "    return max(xs, default=0)"}]
    (_, _, _, r), = _run(items["function"], repos, [_call("edit", path="pkg/calc.py", edits=elsewhere), "Done."])
    assert r == 0.0
    repos.close()


def test_fix_with_pi_edit_is_scored_on_the_repo_afterwards(project: Path):
    items, repos = _episodes(project)
    edit = [{"oldText": "    return None", "newText": "    return out"}]
    (_, c, _, r), = _run(items["fix"], repos, [_call("edit", path="pkg/calc.py", edits=edit), "Fixed."])
    assert r == 1.0 and "Successfully replaced 1 block(s) in pkg/calc.py." in "".join(map(chr, c))
    wrong = [{"oldText": "    return None", "newText": "    return 0"}]
    (_, _, _, r), = _run(items["fix"], repos, [_call("edit", path="pkg/calc.py", edits=wrong), "Fixed."])
    assert r == 0.0
    (_, c, _, r), = _run(items["fix"], repos, [_call("edit", path="pkg/calc.py",
                                                     edits=[{"oldText": "out", "newText": "y"}]), "Done."])
    assert r == 0.0 and "must match exactly one place" in "".join(map(chr, c))  # pi refuses a vague oldText
    (_, _, _, r), = _run(items["fix"], repos, [_call("bash", command="cat ../../etc/passwd"), "Done."])
    assert r == 0.0
    repos.close()


def test_a_whole_task_episode_pays_each_milestone_as_it_is_reached(project: Path):
    items, repos = _episodes(project)
    whole = algorithm.whole_of(items["fix"])
    msgs = pi_env.start(AGENT, whole["env"], json.loads(whole["reference"]))
    assert "The bug is in" not in msgs[1]["content"]  # nothing given away: the task as the eval gives it
    (_, _, _, r), = _run(whole, repos, [_call("read", path="pkg/other.py"), "Done."])
    assert r == 0.0  # never opened the file with the bug
    (_, _, _, r), = _run(whole, repos, [_call("read", path="/app/pkg/calc.py"), "Done."])
    assert r == pytest.approx(0.2)  # found the file
    (_, _, _, r), = _run(whole, repos, [_call("bash", command="cat pkg/calc.py pkg/other.py tests/test_calc.py"),
                                        "Done."])
    assert 0.1 < r < 0.2  # opening around costs a little (the test file is not counted)
    wrong = [{"oldText": "    return None", "newText": "    return 0"}]
    (_, _, _, r), = _run(whole, repos, [_call("read", path="pkg/calc.py"),
                                        _call("edit", path="pkg/calc.py", edits=wrong), "Fixed."])
    assert r == pytest.approx(0.5)  # found the file and the bug's line, but the change is not the fix
    off = [{"oldText": "    out = 0", "newText": "    out = 1"}]
    (_, _, _, r), = _run(whole, repos, [_call("edit", path="pkg/calc.py", edits=off), "Done."])
    assert r == pytest.approx(0.2)  # inside the function, but not the bug's line: no credit for a random change
    elsewhere = [{"oldText": "    return max(xs)", "newText": "    return max(xs, default=0)"}]
    (_, _, _, r), = _run(whole, repos, [_call("edit", path="pkg/calc.py", edits=elsewhere), "Done."])
    assert r == pytest.approx(0.2)  # the right file, the wrong function
    edit = [{"oldText": "    return None", "newText": "    return out"}]
    (_, _, _, r), = _run(whole, repos, [_call("grep", pattern="x"), _call("edit", path="pkg/calc.py", edits=edit),
                                        "Fixed."])
    assert r == pytest.approx(1.0)  # the fix pays every milestone
    repos.close()


def test_a_whole_stage_is_made_from_the_fix_rows():
    pol, events = Pol(), []
    pol.s["stages"] = [["whole", 1]]
    seen = []
    pol.rollouts = lambda batch, k, s: seen.append(batch) or [[([1], [2], [1], 0.0), ([1], [3], [1], 1.0)]
                                                              for _ in batch]
    pol.step = lambda seqs, advs, tokens=None: 0.0
    items = [{"p": [1], "text": "q", "env": {"snap": "s"}, "reference": json.dumps({"stage": "fix", "path": "a.py"})},
             {"p": [2], "text": "q", "env": {"snap": "s"}, "reference": json.dumps({"stage": "file", "gold": ["a.py"]})}]
    algorithm.run("rl", pol, items, events.append, lambda p, a, r: 0.0, random.Random(0), 0.0)
    assert [json.loads(x["reference"])["stage"] for b in seen for x in b] == ["whole"]  # the fix row only
    assert all(json.loads(x["reference"])["path"] == "a.py" for b in seen for x in b)


def test_episodes_stop_at_the_turn_cap_and_each_starts_fresh(project: Path):
    items, repos = _episodes(project)
    eps = _run(items["fix"], repos, [_call("bash", command="ls")], k=3)  # never stops calling tools
    assert len(eps) == 3 and all(r == 0.0 for *_, r in eps)
    edit = [{"oldText": "    return None", "newText": "    return out"}]
    _run(items["fix"], repos, [_call("edit", path="pkg/calc.py", edits=edit), "Fixed."])
    root = repos.episode(items["fix"]["env"])
    assert (Path(root) / "pkg" / "calc.py").read_text() == BUGGY  # one episode's edit never reaches the next
    repos.close()


def test_qwen_xml_and_json_tool_calls_both_parse():
    xml = _call("edit", path="a.py", edits=[{"oldText": "a", "newText": "b"}])
    assert pi_env.parse_calls(xml) == [("edit", {"path": "a.py", "edits": [{"oldText": "a", "newText": "b"}]})]
    js = '<tool_call>{"name": "read", "arguments": {"path": "a.py"}}</tool_call>'
    assert pi_env.parse_calls(js) == [("read", {"path": "a.py"})]
    assert pi_env.parse_calls("no calls here") == []


class EpisodePol(Pol):
    """A policy whose episodes score by item: reward 1 for the first of every two episodes."""

    def __init__(self):
        super().__init__()
        self.stages, self.steps = [], []

    def rollouts(self, batch, k, s):
        self.stages.append({stage for x in batch for stage in [algorithm.stage_of(x)]})
        return [[([1, 2], [3, 4, 5, 6], [1, 0, 0, 1], float(j == 0)) for j in range(k)] for _ in batch]

    def step(self, seqs, advs, tokens=None):
        self.steps.append((seqs, advs, tokens))
        return 0.0


def test_rl_on_episodes_trains_only_the_models_own_tokens():
    items = [{"reference": json.dumps({"stage": st}), "env": {"snap": "s"}, "p": [1]} for st in ("file", "fix")]
    pol = EpisodePol()
    s = {**algorithm.DEFAULTS["rl"], "steps": 2, "prompts_per_step": 1, "samples": 2,
         "stages": [["file", 1], ["fix", 1]]}
    out = algorithm.rl(pol, items, s, lambda ev: None, None, random.Random(0), 0.0)
    assert out["stages"] == [["file", 1], ["fix", 1]] and pol.stages == [{"file"}, {"fix"}]
    seqs, advs, tokens = pol.steps[0]
    assert advs == [[0.5, 0.0, 0.0, 0.5], [-0.5, -0.0, -0.0, -0.5]] and tokens == 4


def test_the_training_file_keeps_each_pieces_episode(project: Path, tmp_path: Path):
    from opentrain.data.datasets import Datasets
    from opentrain.recipes.backends.modal_backend import _rows, prompt_completion, with_episodes

    pieces.build(project)
    out = tmp_path / "train.jsonl"
    Datasets(project).training_file("pieces", out)
    rows = [prompt_completion(r) for r in _rows(out)]
    assert rows and all(r["env"]["files"]["pkg/calc.py"] == BUGGY for r in rows)
    spec = with_episodes({"base_model": "m"}, rows, project)
    assert set(spec["envs"]) == {rows[0]["env"]["snap"]} and "{cwd}" in spec["agent"]["system"]
    assert {t["function"]["name"] for t in spec["agent"]["tools"]} == {"read", "bash", "edit", "write"}


def test_each_step_logs_what_the_model_actually_did(project: Path):
    items, repos = _episodes(project)
    said = []
    turns = [_call("bash", command="grep -rn 'return None' pkg/calc.py"), "pkg/calc.py"]
    n = {"i": 0}

    def sample(prompts, k, temperature, max_new):
        t = turns[min(n["i"], 1)]
        n["i"] += 1
        return [[[ord(ch) for ch in t]] for _ in prompts]

    pi_env.rollouts([items["file"]], 1, sample=sample, render=lambda m: [1], observe=lambda rs: [ord(c) for c in "".join(rs)],
                    decode=lambda ids: "".join(map(chr, ids)), repos=repos, agent=AGENT,
                    s={"max_new_tokens": 512, "temperature": 1.0}, limit=10**6, log=said.append)
    shown = "\n".join(said)
    assert "episode [file] found it among 1 opened after 2 turns" in shown
    assert "model: <tool_call>" in shown and "pi:    pkg/calc.py:5:    return None" in shown
    repos.close()


def test_every_episode_is_handed_over_in_full_to_be_saved(project: Path):
    items, repos = _episodes(project)
    saved = []
    _run_saved = pi_env.rollouts(
        [items["fix"]], 2, sample=lambda prompts, n, t, m: [[[ord(c) for c in "Done."]] for _ in prompts],
        render=lambda m: [ord(c) for c in "P"], observe=lambda rs: [], decode=lambda ids: "".join(map(chr, ids)),
        repos=repos, agent=AGENT, s={"max_new_tokens": 512, "temperature": 1.0}, limit=10**6, save=saved.append)
    assert len(_run_saved[0]) == 2 and len(saved) == 1 and len(saved[0]) == 2
    e = saved[0][0]
    assert e["stage"] == "fix" and e["reward"] == 0.0 and e["why"] == "unchanged" and e["episode"] == "Done."
    repos.close()


def test_a_result_too_long_for_the_context_is_cut_and_the_episode_goes_on(project: Path):
    items, repos = _episodes(project)
    said = {"n": 0}
    turns = [_call("bash", command="python3 -c \"print('x' * 5000)\""), _call("read", path="pkg/calc.py"), "Found."]

    def sample(prompts, n, temperature, max_new):
        t = turns[min(said["n"], len(turns) - 1)]
        said["n"] += 1
        return [[[ord(ch) for ch in t]] for _ in prompts]

    (_, c, _, r), = pi_env.rollouts(
        [items["file"]], 1, sample=sample, render=lambda m: [0] * 100, observe=lambda rs: [ord(ch) for ch in "".join(rs)],
        decode=lambda ids: "".join(map(chr, ids)), repos=repos, agent=AGENT,
        s={"max_new_tokens": 200, "temperature": 1.0}, limit=3000)[0]
    text = "".join(map(chr, c))
    assert "[Output truncated]" in text and r == 1.0  # it went on to read the file after the long output
    repos.close()
