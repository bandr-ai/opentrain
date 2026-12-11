"""Levels 1 and 2: short tasks at one commit (generated bugs, small commits undone at HEAD), and the sealed eval
picked from them with a file-disjoint split."""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from opentrain.data import eval_pick, synth
from opentrain.data.tasks import Controls, HeldoutStore, Store, WithheldStore, read_task

pytestmark = pytest.mark.skipif(
    subprocess.run([sys.executable, "-m", "pytest", "--version"], capture_output=True).returncode,
    reason="pytest not importable")

OPS = '''def clamp(x, lo, hi):
    """Keep x between lo and hi."""
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def mean(xs):
    total = 0
    for x in xs:
        total += x
    return total / len(xs)
'''
TEXT = '''def slug(s):
    out = s.strip().lower()
    return out.replace(" ", "-")


def words(s):
    parts = s.split()
    return len(parts)
'''
NEW_SLUG = '''    out = "-".join(out.split())
    return out.replace("_", "-")'''
NEW_TEST = '''

def test_slug_collapses_spaces_and_underscores():
    assert slug("a  b_c") == "a-b-c"
'''


def _commit(r: Path, msg: str) -> None:
    subprocess.run(["git", "-C", str(r), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(r), "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", msg], check=True)


def _repo(tmp_path: Path) -> Path:
    """A tiny package with tests, then one small commit (level 2) and one that only adds a name (no assertion)."""
    r = tmp_path / "calc"
    (r / "calc").mkdir(parents=True)
    (r / "tests").mkdir()
    (r / "pyproject.toml").write_text('[project]\nname = "calc"\nversion = "0"\n')
    (r / "calc" / "__init__.py").write_text("")
    (r / "calc" / "ops.py").write_text(OPS)
    (r / "calc" / "text.py").write_text(TEXT)
    (r / "tests" / "test_ops.py").write_text(
        "from calc.ops import clamp, mean\n\n\ndef test_clamp():\n    assert clamp(5, 0, 3) == 3\n"
        "    assert clamp(-1, 0, 3) == 0\n    assert clamp(2, 0, 3) == 2\n\n\ndef test_mean():\n"
        "    assert mean([1, 2, 3]) == 2\n")
    (r / "tests" / "test_text.py").write_text(
        'from calc.text import slug, words\n\n\ndef test_slug():\n    assert slug(" Hello World ") == "hello-world"\n'
        '\n\ndef test_words():\n    assert words("a b  c") == 3\n')
    subprocess.run(["git", "init", "-q", str(r)], check=True)
    _commit(r, "Start calc")
    (r / "calc" / "ops.py").write_text(OPS + "\n\ndef double(x):\n    y = x * 2\n    return y\n")
    (r / "tests" / "test_ops.py").write_text((r / "tests" / "test_ops.py").read_text().replace(
        "import clamp, mean", "import clamp, double, mean") + "\n\ndef test_double():\n    assert double(2) == 4\n")
    _commit(r, "Add double")  # undone, the test module cannot import: not a level 2 task
    (r / "calc" / "text.py").write_text(TEXT.replace('    return out.replace(" ", "-")', NEW_SLUG))
    (r / "tests" / "test_text.py").write_text((r / "tests" / "test_text.py").read_text() + NEW_TEST)
    _commit(r, "Slugs collapse runs of spaces and turn underscores into dashes\n\nA title with two spaces gave a "
               "double dash.")
    return r


@pytest.fixture
def here_python(monkeypatch):
    monkeypatch.setattr("opentrain.data.synth.test_command",
                        lambda project, tests: f"{sys.executable} -m pytest -q -p no:cacheprovider " + " ".join(tests))


def _state(tmp_path: Path) -> Path:
    state = tmp_path / "state" / ".opentrain"
    state.mkdir(parents=True)
    return state


def test_verdict_drops_crashes_and_import_only_failures():
    ok = "F.\nE       assert 2 == 3\nFAILED tests/t.py::test_a - assert 2 == 3\n1 failed"
    assert synth.verdict(1, ok) == (None, ["tests/t.py::test_a"])
    assert synth.verdict(0, "1 passed")[0] == "tests do not catch it"
    assert synth.verdict(2, "ERROR tests/t.py - ImportError: cannot import name 'f'")[0] == \
        "fails only at collection or import"
    imp = "E   ImportError: cannot import name 'f'\nFAILED tests/t.py::test_a - ImportError: cannot import name 'f'"
    assert synth.verdict(1, imp)[0] == "fails only at collection or import"
    many = "\n".join(f"FAILED tests/t.py::test_{i} - assert 0" for i in range(11))
    assert synth.verdict(1, many)[0].startswith("more than 10 tests fail")
    typeerr = "E   TypeError: 'NoneType' object is not subscriptable\nFAILED tests/t.py::test_a - TypeError: 'None..."
    assert synth.verdict(1, typeerr, level=1)[0] is None  # a behaviour change at level 1
    assert synth.verdict(1, typeerr, level=2)[0] == "no test fails on an assertion"


def test_the_instruction_shows_the_error_only_when_asked():
    out = "E       assert 2 == 3\n"
    assert "The failure:" in synth.instruction(["t::a"], out, show_error=True)
    shown = synth.instruction(["t::a"], out, show_error=False)
    assert "The failure:" not in shown and "assert 2 == 3" not in shown and "- t::a" in shown


def test_levels_one_and_two_share_one_commit_and_prove_locally(tmp_path, here_python):
    from opentrain.data.certify import certify

    r = _repo(tmp_path)
    state = _state(tmp_path)
    head = subprocess.run(["git", "-C", str(r), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    out = synth.generate(r, tmp_path / "out", limit=4, per_function=2, workers=2, store=Store(state), state=state)
    assert out["by_level"][1] and len(out["by_level"][1]) <= 4
    assert out["by_level"][2] == [f"calc-replay-{head[:10]}"]
    assert out["dropped"].get("level 2: fails only at collection or import") == 1  # "Add double"
    t = read_task(Store(state).folder(out["by_level"][2][0]))
    assert t.base_commit == t.reference_commit == head and t.timeout == 300
    assert t.instruction.startswith("Slugs collapse runs of spaces")
    assert t.instruction.rstrip().endswith(
        "The tests that check it: tests/test_text.py::test_slug_collapses_spaces_and_underscores")
    assert "assert" not in t.instruction  # names only, no error output
    assert t.meta["level"] == 2 and t.meta["commit"] == head and t.meta["files"] == ["calc/text.py"]
    assert t.meta["instruction_source"] == "commit" and t.meta["eval_ok"]
    assert '-    out = "-".join(out.split())' in t.start_patch  # the commit's lines, taken out at HEAD
    toml = tomllib.loads((Store(state).folder(t.task_id) / "task.toml").read_text())
    assert toml["opentrain"]["level"] == 2 and toml["opentrain"]["knobs"]["tests_from"] == "commit"
    assert toml["agent"]["timeout_sec"] == 300
    # the verifier puts the tests back as they are at HEAD, so editing them cannot pass; it runs whole test files
    folder = Store(state).folder(t.task_id)
    assert "test_slug_collapses" in (folder / "tests" / "files" / "tests" / "test_text.py").read_text()
    assert 'cp -R "$HERE/files/." .' in (folder / "tests" / "test.sh").read_text() and "tests/test_text.py" in t.test_command
    # the oracle passes and doing nothing fails, in a fresh box built from the folder (as tasks_prove where=local)
    for tid in (t.task_id, out["by_level"][1][0]):
        c = certify(Store(state).folder(tid))
        assert c.reference and c.noop is False, (tid, c)
    g = read_task(Store(state).folder(out["by_level"][1][0]))
    assert g.meta["level"] == 1 and set(g.meta["knobs"]) == {"error_shown", "bugs"} and g.timeout == 300


def test_knobs_are_fixed_by_the_seed(tmp_path, here_python):
    r = _repo(tmp_path)
    runs = []
    for k in range(2):
        out = synth.generate(r, tmp_path / f"out{k}", limit=20, levels=(1,), workers=2, seed=3)
        runs.append({i: json.loads((tmp_path / f"out{k}" / i / "meta.json").read_text())["knobs"] for i in out["kept"]})
    assert runs[0] == runs[1]
    assert {k["error_shown"] for k in runs[0].values()} == {True, False}


def test_two_bugs_in_one_file_need_both_fixed(tmp_path, here_python, monkeypatch):
    monkeypatch.setattr(synth, "PAIR_SHARE", 1.0)
    r = _repo(tmp_path)
    out = synth.generate(r, tmp_path / "out", limit=20, levels=(1,), per_function=1, workers=2)
    pairs = [i for i in out["kept"] if json.loads((tmp_path / "out" / i / "meta.json").read_text())["knobs"]["bugs"] == 2]
    assert pairs
    meta = json.loads((tmp_path / "out" / pairs[0] / "meta.json").read_text())
    assert len(meta["functions"]) == 2 and "+" in read_task(tmp_path / "out" / pairs[0]).source_session
    patch = (tmp_path / "out" / pairs[0] / "environment" / "start.patch").read_text()
    assert patch.count("\n-") >= 2 and patch.count("\n+") >= 2


def test_sealed_files_are_left_alone_and_the_time_cap_stops_it(tmp_path, here_python):
    r = _repo(tmp_path)
    out = synth.generate(r, tmp_path / "out", limit=20, workers=2, exclude_files={"calc/text.py"})
    files = {json.loads((tmp_path / "out" / i / "meta.json").read_text())["file"] for i in out["kept"]}
    assert files == {"calc/ops.py"} and out["passed_over"].get("changes a file the sealed eval uses") == 1
    capped = synth.generate(r, tmp_path / "out2", limit=20, workers=1, minutes=0)
    assert capped["capped"] and capped["tried"] < out["tried"]


def test_a_level_two_instruction_is_the_linked_session_request(tmp_path, here_python):
    r = _repo(tmp_path)
    state = _state(tmp_path)
    (state / "traces").mkdir()
    calls = [{"function": {"name": "write", "arguments": json.dumps({"path": p, "content": c})}}
             for p, c in (("calc/text.py", NEW_SLUG + "\n"), ("tests/test_text.py", NEW_TEST))]
    row = {"messages": [{"role": "system", "content": "s"},
                        {"role": "user", "content": "slugs should squash double spaces, and underscores too"},
                        {"role": "assistant", "content": "", "tool_calls": calls}],
           "meta": {"kind": "session", "trace": "sess-1", "repo": str(r),
                    "requests": [{"start": 1, "end": 3, "key": "sess-1:0", "request": 0}]}}
    (state / "traces" / "sessions.jsonl").write_text(json.dumps(row) + "\n")
    out = synth.generate(r, tmp_path / "out", limit=1, levels=(2,), workers=1, state=state)
    t = read_task(tmp_path / "out" / out["kept"][0])
    assert t.instruction.startswith("slugs should squash double spaces") and "Slugs collapse" not in t.instruction
    assert t.meta["instruction_source"] == "session" and t.meta["linked_sessions"] == ["sess-1"]
    # the seen-in-training check knows its session
    assert eval_pick.seen(t, {"sess-1"}, "")


def _pool(tmp_path: Path, monkeypatch) -> tuple[Path, dict]:
    monkeypatch.setattr("opentrain.data.synth.test_command",
                        lambda project, tests: f"{sys.executable} -m pytest -q -p no:cacheprovider " + " ".join(tests))
    r = _repo(tmp_path)
    state = _state(tmp_path)
    out = synth.generate(r, tmp_path / "out", limit=20, workers=2, store=Store(state), state=state)
    return state, out


def test_pick_levels_mixes_levels_one_per_function_and_withholds_shared_files(tmp_path, monkeypatch):
    state, out = _pool(tmp_path, monkeypatch)
    before = set(Store(state).ids())
    r = eval_pick.pick_levels(state, n=3)
    sealed = [i for v in r["sealed"].values() for i in v]
    assert r["counts"]["2"] == 1 and r["counts"]["1"] == 2 and r["target"] == {"1": 2, "2": 1}
    held = list(HeldoutStore(state))
    spots = [(f, fn) for t in held for f in eval_pick.target_files(t) for fn in t.meta["functions"]]
    assert len(spots) == len(set(spots))  # one task per function
    assert len({f for t in held for f in eval_pick.target_files(t)}) == 2  # both files used before any repeats
    # file-disjoint: no training task targets a sealed file; those were set aside, not deleted
    sealed_files = eval_pick.sealed_files(state)
    assert not any(eval_pick.target_files(t) & sealed_files for t in Store(state))
    assert set(r["set_aside_for_shared_files"]) == set(WithheldStore(state).ids())
    assert set(Store(state).ids()) | set(WithheldStore(state).ids()) | set(sealed) == before
    # and generation after the pick leaves those files alone
    assert eval_pick.sealed_files(state, str(tmp_path / "calc")) == sealed_files


def test_pick_levels_fills_a_short_level_and_skips_weak_unsolvable_and_seen(tmp_path, monkeypatch):
    state, out = _pool(tmp_path, monkeypatch)
    store = Store(state)
    l1 = out["by_level"][1]
    (store.folder(l1[0]) / "controls.json").write_text(json.dumps({"reference": True, "noop": False}))
    weak = store.folder(l1[0])
    monkeypatch.setattr(Store, "controls", lambda self, tid: type("C", (), {"weak": tid == weak.name})())
    meta = json.loads((store.folder(l1[1]) / "meta.json").read_text())
    (store.folder(l1[1]) / "meta.json").write_text(json.dumps({**meta, "unsolvable": True}))
    data = state / "data"
    data.mkdir()
    (data / "train.jsonl").write_text(json.dumps({"messages": [], "meta": {"session": "replay:x"}}) + "\n")
    monkeypatch.setattr(eval_pick, "seen", lambda t, s, x: "in training" if t.meta.get("level") == 2 else None)
    r = eval_pick.pick_levels(state, n=4, dry_run=True)
    assert r["counts"]["2"] == 0 and r["short"] == {"2": 2} and r["counts"]["1"] >= 2  # level 1 fills
    assert {x["task_id"] for x in r["seen_in_training"]} == set(out["by_level"][2])
    why = {x["task_id"]: x["why"] for x in r["left_out"]}
    assert why[l1[0]].startswith("its tests fail only") and why[l1[1]] == "no teacher solved it"
    assert not HeldoutStore(state).ids()  # dry run


def test_the_tier_pick_still_skips_weak_tasks(tmp_path, monkeypatch):
    state, out = _pool(tmp_path, monkeypatch)
    monkeypatch.setattr(Store, "controls", lambda self, tid: Controls(True, False))
    r = eval_pick.pick(state, n=10, dry_run=True)
    assert r["easy_generated"] >= 1  # the tier pick's easy slice still takes generated bugs when real ones are short
    monkeypatch.setattr(Store, "controls", lambda self, tid: type("C", (), {"weak": True})())
    assert eval_pick.pick(state, n=10, dry_run=True)["easy_generated"] == 0



def test_level_two_takes_up_to_three_code_files_and_sixty_added_lines(tmp_path):
    from opentrain.data import replay

    r = tmp_path / "pkg"
    (r / "pkg").mkdir(parents=True)
    (r / "pkg" / "__init__.py").write_text("")
    subprocess.run(["git", "init", "-q", str(r)], check=True)
    _commit(r, "Start")

    def change(names: list[str], lines: int, msg: str) -> None:
        for i, name in enumerate(names):
            body = "".join(f"V{j} = {j}\n" for j in range(lines // len(names) + (i < lines % len(names))))
            (r / "pkg" / name).write_text(((r / "pkg" / name).read_text() if (r / "pkg" / name).exists() else "")
                                          + body)
        _commit(r, msg)

    change(["a.py", "b.py", "c.py"], 60, "three files, sixty lines")  # kept by size
    change(["a.py", "b.py", "c.py", "d.py"], 8, "four files")  # too many files
    change(["a.py"], 61, "sixty-one lines")  # too many lines
    head = subprocess.run(["git", "-C", str(r), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dropped: dict[str, int] = {}
    list(replay.candidates(r, head, dropped=dropped))
    assert dropped == {"not a small Python commit": 2, "no tests cover it": 1}


def test_a_task_that_fails_its_controls_in_docker_is_never_sealed_and_a_pass_is_handed_to_the_eval(tmp_path,
                                                                                                    monkeypatch):
    """Dec 11: tasks kept by the Mac check failed in their container (data from a sibling repo, tests that skip
    without torch); the eval found out only when scoring. A container failure from generation keeps a task out of
    the sealed set, and a container pass goes with it so the eval does not build and run it again."""
    state, out = _pool(tmp_path, monkeypatch)
    store = Store(state)
    l1 = out["by_level"][1]
    bad, good = l1[0], l1[1]
    for tid, ok in ((bad, False), (good, True)):
        (store.folder(tid) / "container.json").write_text(json.dumps(
            {"where": "docker", "digest": store.get(tid).digest(), "reference": ok, "noop": False, "ok": ok}))
    r = eval_pick.pick_levels(state, n=4, dry_run=True)
    assert {x["task_id"]: x["why"] for x in r["left_out"]}[bad] == "its controls fail in its container"
    assert [i for v in r["sealed"].values() for i in v][0] == good  # proved ones are sealed first
    r = eval_pick.pick_levels(state, n=4)
    assert r["controls_handed_to_eval"] == 1
    proofs = json.loads((HeldoutStore(state).root / "proofs-docker.json").read_text())
    assert proofs == {HeldoutStore(state).get(good).digest(): {"task": good, "ok": True, "why": "",
                                                               "fail_before": None}}


def test_a_container_run_that_never_happened_says_nothing_about_the_task(tmp_path, monkeypatch):
    state, out = _pool(tmp_path, monkeypatch)
    store = Store(state)
    tid = out["by_level"][1][0]
    (store.folder(tid) / "container.json").write_text(json.dumps(
        {"where": "docker", "digest": store.get(tid).digest(), "reference": None, "noop": None, "ok": False}))
    assert eval_pick.container_proof(store, store.get(tid)) is None
    (store.folder(tid) / "container.json").write_text(json.dumps(
        {"where": "docker", "digest": "changed", "reference": False, "noop": False, "ok": False}))
    assert eval_pick.container_proof(store, store.get(tid)) is None  # another version of the task
