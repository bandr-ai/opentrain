"""Tiers, the instruction check and the eval pick, on small real git repos."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

from opentrain.data.eval_pick import seen
from opentrain.data.instruction_check import check
from opentrain.data.tier import features, tier


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


def _repo(tmp_path: Path, files: dict[str, str]) -> tuple[Path, str]:
    repo = tmp_path / "r"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@t")
    _git(repo, "config", "user.name", "t")
    _write(repo, files)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    return repo, _git(repo, "rev-parse", "HEAD")


def _write(repo: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)


def _commit(repo: Path, files: dict[str, str]) -> str:
    _write(repo, files)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "change")
    return _git(repo, "rev-parse", "HEAD")


BODY = "".join(f"x{i} = {i}\n" for i in range(400))


def test_a_one_line_fix_named_by_its_test_is_easy(tmp_path):
    repo, base = _repo(tmp_path, {"pkg/m.py": "def add(a, b):\n    return a - b\n",
                                  "tests/test_m.py": "from pkg.m import add\n\ndef test_add():\n    assert add(1, 2) == 3\n"})
    ref = _commit(repo, {"pkg/m.py": "def add(a, b):\n    return a + b\n"})
    f = features(str(repo), base, ref, ["tests/test_m.py"])
    assert f["files"] == 1 and f["hunks"] == 1 and f["named"]
    assert tier(f) == "easy"


def test_a_sizeable_change_across_three_files_is_hard(tmp_path):
    repo, base = _repo(tmp_path, {f"pkg/{n}.py": f"def {n}():\n    return 0\n" for n in "abc"})
    more = "".join(f"    v{i} = {i}\n" for i in range(20))
    ref = _commit(repo, {f"pkg/{n}.py": f"def {n}():\n{more}    return 1\n" for n in "abc"})
    assert tier(features(str(repo), base, ref)) == "hard"


def test_spreading_the_same_change_apart_raises_difficulty(tmp_path):
    repo, base = _repo(tmp_path, {"m.py": "a = 0\n" + BODY + "b = 0\n", "n.py": "a = 0\nb = 0\n"})
    ref = _commit(repo, {"m.py": "a = 1\n" + BODY + "b = 1\n", "n.py": "a = 1\nb = 1\n"})
    far = features(str(repo), base, ref)
    assert far["spread"] >= 200 and far["hunks"] == 3


def test_ability_from_results_and_pass_chance_agree():
    from opentrain.data.tier import ability, pass_chance

    results = [(-2.0, True), (-1.0, True), (0.0, True), (0.0, False), (1.0, False), (2.0, False)]
    theta = ability(results)
    assert -1.0 < theta < 1.0
    assert pass_chance(-2.0, theta) > 0.5 > pass_chance(2.0, theta)


def test_a_fix_no_test_names_is_medium(tmp_path):
    repo, base = _repo(tmp_path, {"m.py": "def helper():\n    return 0\n", "tests/test_m.py": "def test_x():\n    pass\n"})
    ref = _commit(repo, {"m.py": "def helper():\n    return 1\n"})
    assert tier(features(str(repo), base, ref, ["tests/test_m.py"])) == "medium"


def test_a_short_path_with_one_match_becomes_the_full_path(tmp_path):
    repo, base = _repo(tmp_path, {"api/tests/test_x.py": "def test_a():\n    pass\n", "api/x.py": "y = 1\n"})
    ref = _commit(repo, {"api/x.py": "y = 2\n"})
    text, problems = check("Make tests/test_x.py pass by fixing the value in the module.", str(repo), base, ref,
                           ["api/tests/test_x.py"])
    assert problems == [] and "api/tests/test_x.py" in text


def test_naming_a_test_only_the_grader_has_is_fine(tmp_path):
    repo, base = _repo(tmp_path, {"x.py": "y = 1\n", "tests/test_x.py": "def test_old():\n    pass\n"})
    ref = _commit(repo, {"x.py": "y = 2\n", "tests/test_x.py": "def test_old():\n    pass\n\ndef test_new():\n    pass\n"})
    assert check("Fix the value so test_new and test_old pass again.", str(repo), base, ref, ["tests/test_x.py"])[1] == []


def test_a_long_message_that_mentions_a_review_is_kept(tmp_path):
    repo, base = _repo(tmp_path, {"x.py": "y = 1\n"})
    ref = _commit(repo, {"x.py": "y = 2\n"})
    msg = ("Close the timeout gap, per review on #47: a check that catches its own timeout loops forever, "
           "so the runner must kill the process group and report the check as failed instead of passed.")
    assert check(msg, str(repo), base, ref)[1] == []
    assert check("Fix the cache so resume counts it", str(repo), base, ref)[1] == []


def test_pointing_outside_the_box_or_stopping_mid_sentence_is_a_problem(tmp_path):
    repo, base = _repo(tmp_path, {"x.py": "y = 1\n"})
    ref = _commit(repo, {"x.py": "y = 2\n"})
    assert check("Harden PR 41 review edge cases in the parser module.", str(repo), base, ref)[1]
    assert check("Fix the value like u said earlier in the morning.", str(repo), base, ref)[1]
    assert check("first do the cleanup and then make the", str(repo), base, ref)[1]
    assert check("Change the default value of y in x.py from 1 to 2.", str(repo), base, ref)[1] == []


def test_a_task_whose_session_or_lines_were_trained_on_is_seen(tmp_path):
    repo, base = _repo(tmp_path, {"m.py": "def f():\n    return 0\n"})
    line = "return compute_the_weighted_total(items, weights=default_weights)"
    ref = _commit(repo, {"m.py": f"def f():\n    {line}\n"})
    task = SimpleNamespace(repo=str(repo), base_commit=base, reference_commit=ref, test_files=(),
                           source_session="s1", meta={}, start_patch="")
    assert seen(task, {"s1"}, "") is not None
    assert seen(task, set(), json.dumps({"path": "m.py", "new_string": f"    {line}\n"})) is not None
    assert seen(task, set(), "unrelated edits") is None


def test_a_squash_merge_suffix_is_dropped_not_rejected(tmp_path):
    repo, base = _repo(tmp_path, {"x.py": "y = 1\n"})
    ref = _commit(repo, {"x.py": "y = 2\n"})
    text, problems = check("Raise the default value of y in x.py (#47)", str(repo), base, ref)
    assert problems == [] and "#47" not in text
