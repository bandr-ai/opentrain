"""Generated tasks: one exact edit per bug, kept only when the repo's own tests catch it, answer = the reverse."""

from __future__ import annotations

import ast
import random
import subprocess
import sys
from pathlib import Path

import pytest

from opentrain.data import synth
from opentrain.data.tasks import HeldoutStore, Store, read_task, split_store

SRC = '''def clamp(x, lo, hi):
    """Keep x between lo and hi."""
    if x < lo:
        return lo
    if x > hi and hi is not None:
        return hi
    total = x + 0
    return total
'''


def _mods(src: str) -> dict[str, str | None]:
    fn = ast.parse(src).body[0]
    starts = synth._offsets(src)
    return {name: m(src, fn, starts, random.Random(1)) for name, m in synth.MODIFIERS.items()}


def test_each_modifier_makes_one_small_edit_that_still_parses():
    out = _mods(SRC)
    assert out["flip_compare"] and ("x >= lo" in out["flip_compare"] or "x <= hi" in out["flip_compare"]
                                    or "is not None" in out["flip_compare"])
    assert out["flip_bool"] and "or hi is" in out["flip_bool"]
    assert out["swap_arith"] and "x - 0" in out["swap_arith"]
    assert out["off_by_one"] and "x + 1" in out["off_by_one"]
    assert out["invert_if"] and "if not (" in out["invert_if"]
    assert out["return_none"] and "return None" in out["return_none"]
    for new in out.values():
        if new:
            ast.parse(new)
            changed = [a for a, b in zip(SRC.splitlines(), new.splitlines()) if a != b]
            assert len(changed) == 1  # one line, the bug and nothing else


def _repo(tmp_path: Path) -> Path:
    r = tmp_path / "proj"
    (r / "pkg").mkdir(parents=True)
    (r / "tests").mkdir()
    (r / "pyproject.toml").write_text('[project]\nname = "pkg"\nversion = "0"\n')
    (r / "pkg" / "__init__.py").write_text("")
    (r / "pkg" / "util.py").write_text(SRC)
    (r / "tests" / "test_util.py").write_text(
        "from pkg.util import clamp\n\n\ndef test_clamp():\n    assert clamp(5, 0, 3) == 3\n    assert clamp(-1, 0, 3) == 0\n"
        "    assert clamp(2, 0, 3) == 2\n")
    subprocess.run(["git", "init", "-q", str(r)], check=True)
    subprocess.run(["git", "-C", str(r), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(r), "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "c"], check=True)
    return r


def test_only_functions_a_test_names_are_candidates(tmp_path):
    r = _repo(tmp_path)
    assert [(f, n) for f, n, _, _ in synth.candidates(r, "HEAD")] == [("pkg/util.py", "clamp")]


@pytest.mark.skipif(subprocess.run([sys.executable, "-m", "pytest", "--version"], capture_output=True).returncode,
                    reason="pytest not importable")
def test_generated_tasks_are_caught_by_the_tests_and_never_sealed(tmp_path, monkeypatch):
    monkeypatch.setattr("opentrain.data.synth.test_command", lambda project, tests: f"{sys.executable} -m pytest -q "
                        + " ".join(tests))
    r = _repo(tmp_path)
    state = tmp_path / "state" / ".opentrain"
    state.mkdir(parents=True)
    out = synth.generate(r, tmp_path / "out", limit=3, per_function=3, store=Store(state))
    assert out["kept"] and out["tried"] >= len(out["kept"])
    t = read_task(Store(state).folder(out["kept"][0]))
    assert t.start_patch and t.meta["source"] == "generated" and t.source_session.startswith("generated:")
    assert "fail" in t.instruction and "tests/test_util.py" in t.instruction
    folder = Store(state).folder(t.task_id)
    assert (folder / "environment" / "start.patch").read_text() == t.start_patch
    assert "COPY start.patch" in (folder / "environment" / "Dockerfile").read_text()
    split_store(state, 0.5)
    assert not HeldoutStore(state).ids()  # generated tasks train only


@pytest.mark.skipif(subprocess.run([sys.executable, "-m", "pytest", "--version"], capture_output=True).returncode,
                    reason="pytest not importable")
def test_generate_reports_live_counts_and_says_what_it_is_doing(tmp_path, monkeypatch):
    # the UI shows kept / tried / dropped while the job runs, and a line before the first bug lands
    monkeypatch.setattr("opentrain.data.synth.test_command", lambda project, tests: f"{sys.executable} -m pytest -q "
                        + " ".join(tests))
    r = _repo(tmp_path)
    seen: list[dict] = []
    said: list[str] = []
    out = synth.generate(r, tmp_path / "out", limit=3, per_function=3, progress=seen.append, say=said.append)
    assert seen[0] == {"kept": 0, "tried": 0, "dropped": {}, "limit": 3, "by_level": {"1": 0, "2": 0}}
    last = seen[-1]
    assert last["kept"] == len(out["kept"]) and last["tried"] == out["tried"] and last["dropped"] == out["dropped"]
    assert all(a["tried"] <= b["tried"] for a, b in zip(seen, seen[1:]))
    assert said[0].startswith("copying proj") and said[1].startswith("checking candidates")


@pytest.mark.parametrize("layout", ["flat", "package"])
def test_small_return_function_generates_verified_bug(tmp_path, monkeypatch, layout):
    repo = _repo(tmp_path)
    (repo / "pkg/util.py").write_text("def clamp(x, lo, hi):\n    return min(max(x, lo), hi)\n")
    if layout == "flat":
        (repo / "pkg/util.py").rename(repo / "util.py")
        test = repo / "tests/test_util.py"
        (repo / "util_test.py").write_text(test.read_text().replace("pkg.util", "util"))
        test.unlink()
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "small helper"], cwd=repo, check=True)
    monkeypatch.setattr(synth, "test_command", lambda project, tests:
                        f"{sys.executable} -m pytest -q " + " ".join(tests))
    result = synth.generate(repo, tmp_path / "out", limit=1, levels=(1,))
    assert result["kept"]


def test_partial_cache_recovers(tmp_path, monkeypatch):
    from opentrain.data import workspace

    monkeypatch.setattr(workspace, "ENV_CACHE", tmp_path)
    builds = []

    def build(home):
        builds.append(home)
        (home / "env").mkdir()
        (home / "env/pytest").touch()

    def fetch():
        return workspace._cached_build("sample", "env", build, valid=lambda p: (p / "pytest").exists())[0]

    env = fetch()
    assert fetch() == env and len(builds) == 1
    (env / "pytest").unlink()
    assert fetch() == env and len(builds) == 2


def test_sample_repository(tmp_path):
    from opentrain.recipes.workshop_sample import create

    repo = tmp_path / "sample"
    create(repo)
    with pytest.raises(FileExistsError):
        create(repo)
    subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=repo, check=True)
    assert len(list(synth.candidates(repo, "HEAD"))) == 10
