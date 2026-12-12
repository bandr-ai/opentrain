"""Generated tasks beyond Python: the language adapters wired into level 1 and 2 generation, the container boxes
that check them, and the grader that puts back what the frozen command reads."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

pytest.importorskip("tree_sitter_language_pack")  # the langs extra

from toy_lang import ToyJS, ToyRust  # noqa: E402

from opentrain.data import lang, mine, replay, synth  # noqa: E402
from opentrain.data.lang.base import Outcome  # noqa: E402
from opentrain.data.tasks import Task, read_task  # noqa: E402

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(not NODE, reason="node not installed")


def _docker_ok() -> bool:
    try:
        return bool(shutil.which("docker")) and subprocess.run(["docker", "info"], capture_output=True,
                                                               timeout=30).returncode == 0
    except subprocess.TimeoutExpired:
        return False


needs_docker = pytest.mark.skipif(not _docker_ok(), reason="Docker not available")


@pytest.fixture
def toy_images():
    """Untag the check images the toy repos made (their layers stay cached)."""
    yield
    tags = subprocess.run(["docker", "images", "--format", "{{.Repository}}:{{.Tag}}", "opentrain-generate"],
                          capture_output=True, text=True).stdout.split()
    toys = [t for t in tags if ":toyjs-" in t]
    if toys:
        subprocess.run(["docker", "rmi", *toys], capture_output=True)

MATH = """function clamp(x, lo, hi) {
  if (x < lo) {
    return lo;
  }
  if (x > hi) {
    return hi;
  }
  return x;
}

function total(xs) {
  let t = 0;
  for (const x of xs) {
    t = t + x;
  }
  return t;
}

function scale(x) {
  return x * 3;
}

module.exports = { clamp, total, scale };
"""
MATH_TEST = """const test = require('node:test');
const assert = require('node:assert');
const { clamp, total, scale } = require('../src/math.js');

test('clamp keeps x between lo and hi', () => {
  assert.strictEqual(clamp(5, 0, 3), 3);
  assert.strictEqual(clamp(-1, 0, 3), 0);
  assert.strictEqual(clamp(2, 0, 3), 2);
});

test('total adds them up', () => {
  assert.strictEqual(total([1, 2, 3]), 6);
});

test('scale triples', () => {
  assert.strictEqual(scale(2), 6);
});
"""
VITE = "function plugin() {\n  const x = 1;\n  return x + 1;\n}\nmodule.exports = { plugin };\n"
PY_OPS = "def double(x):\n    y = x * 2\n    return y\n"
PY_TEST = "from calc.ops import double\n\n\ndef test_double():\n    assert double(2) == 4\n"


def _commit(r: Path, msg: str) -> None:
    subprocess.run(["git", "-C", str(r), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(r), "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", msg],
                   check=True)


def _js_repo(tmp_path: Path, python: bool = False) -> Path:
    r = tmp_path / "mixed"
    (r / "src").mkdir(parents=True)
    (r / "test").mkdir()
    (r / "package.json").write_text(json.dumps({"name": "mixed", "version": "1.0.0", "private": True}))
    (r / ".gitignore").write_text("node_modules\n")
    (r / "src" / "math.js").write_text(MATH)
    (r / "test" / "math.test.js").write_text(MATH_TEST)
    (r / "vite.config.js").write_text(VITE)  # mentions nothing, but must never get a bug anyway
    (r / "test" / "plugin.test.js").write_text(
        "const test = require('node:test');\nconst { plugin } = require('../vite.config.js');\n"
        "test('plugin', () => { if (plugin() !== 2) throw new Error('x'); });\n")
    if python:
        (r / "calc").mkdir()
        (r / "tests").mkdir()
        (r / "pyproject.toml").write_text('[project]\nname = "calc"\nversion = "0"\n')
        (r / "calc" / "__init__.py").write_text("")
        (r / "calc" / "ops.py").write_text(PY_OPS)
        (r / "tests" / "test_ops.py").write_text(PY_TEST)
    subprocess.run(["git", "init", "-q", str(r)], check=True)
    _commit(r, "Start")
    return r


@pytest.fixture
def toy(monkeypatch):
    """Only the throwaway adapters, whatever real ones are installed."""
    monkeypatch.setattr(lang, "ADAPTERS", {"toyjs": ToyJS(), "toyrust": ToyRust()})
    monkeypatch.setattr(lang, "_loaded", True)


# ---------------------------------------------------------------- candidates, bugs, commands, verdicts


def test_candidates_cover_both_languages_and_leave_configs_and_tests_alone(tmp_path, toy):
    r = _js_repo(tmp_path, python=True)
    got = [(f, n, t) for f, n, _, t in synth.candidates(r, "HEAD")]
    assert ("calc/ops.py", "double", ["tests/test_ops.py"]) in got
    assert {(f, n) for f, n, _ in got if f.endswith(".js")} == {("src/math.js", n) for n in ("clamp", "total", "scale")}
    assert all(t == ["test/math.test.js"] for f, _, t in got if f.endswith(".js"))


def test_bugs_are_one_exact_edit_that_still_parses(tmp_path, toy):
    r = _js_repo(tmp_path)
    found = list(synth.bugs(r, "HEAD", per_function=4, seed=1))
    assert found and all(b.file == "src/math.js" for b, _ in found)
    assert {b.modifier for b, _ in found} <= set(ToyJS.supports)
    for b, tests in found:
        lines = [ln for ln in b.patch.splitlines() if ln[:1] in "+-" and not ln.startswith(("+++", "---"))]
        assert len(lines) == 2 and tests == ["test/math.test.js"]


def test_the_command_is_the_adapters_and_python_keeps_pytest(tmp_path, toy):
    files = ["web/package.json", "web/src/a.js", "web/test/a.test.js", "pyproject.toml", "pkg/m.py"]
    cmd = synth.command_for(files, "web/src/a.js", ["web/test/a.test.js"], lambda p: None)
    assert cmd == "cd web && node --test --test-reporter=tap test/a.test.js"
    assert "pytest" in synth.command_for(files, "pkg/m.py", ["tests/test_m.py"], lambda p: None)
    assert synth.language("web/src/a.js") == "toyjs" and synth.language("pkg/m.py") == "python"


def test_verdict_reads_another_language_through_its_outcome():
    o = lambda **k: Outcome(**k)  # noqa: E731
    assert synth.verdict(0, "", outcome=o(passed=["a"]))[0] == "tests do not catch it"
    assert synth.verdict(124, "timed out", outcome=o(parsed=False))[0] == "environment error or timeout"
    assert synth.verdict(1, "", outcome=o(failed=["a"], build_error=True))[0] == "fails only at build"
    assert synth.verdict(1, "", outcome=o())[0] == "fails only at build"
    assert synth.verdict(1, "junk", outcome=o(parsed=False))[0] == "environment error or timeout"
    many = o(failed=[f"t{i}" for i in range(11)], assertion=True)
    assert synth.verdict(1, "", outcome=many)[0].startswith("more than 10 tests fail")
    thrown = o(failed=["t::a", "t::a"])
    assert synth.verdict(1, "", outcome=thrown) == (None, ["t::a"])
    assert synth.verdict(1, "", 2, outcome=thrown)[0] == "no test fails on an assertion"
    assert synth.verdict(1, "", 2, outcome=o(failed=["t::a"], assertion=True))[0] is None


def test_the_instruction_shows_the_adapters_messages():
    shown = synth.instruction(["t::a"], "raw runner output", True, ["Expected 3, got 4", ""])
    assert "Expected 3, got 4" in shown and "raw runner output" not in shown
    assert "Expected" not in synth.instruction(["t::a"], "", False, ["Expected 3, got 4"])


def test_rust_inline_tests_count_as_tests_and_are_never_bugged(tmp_path, toy):
    r = tmp_path / "crate"
    (r / "src").mkdir(parents=True)
    (r / "Cargo.toml").write_text('[package]\nname = "c"\nversion = "0.1.0"\n')
    (r / "src" / "lib.rs").write_text(
        "pub fn double(x: i32) -> i32 {\n    x * 2\n}\n\n#[cfg(test)]\nmod tests {\n    use super::*;\n"
        "    fn helper() -> i32 { double(1) }\n    #[test]\n    fn doubles() { assert_eq!(helper(), 2); }\n}\n")
    (r / "tests").mkdir()
    (r / "tests" / "it.rs").write_text("#[test]\nfn nothing() {}\n")
    subprocess.run(["git", "init", "-q", str(r)], check=True)
    _commit(r, "Start")
    src = (r / "src" / "lib.rs").read_text()
    assert synth.inline_tests_at("src/lib.rs", src) == src.index("#[cfg(test)]")
    assert synth.inline_tests_at("src/lib.py", src) is None
    got = [(f, n, t) for f, n, _, t in synth.candidates(r, "HEAD")]
    assert got == [("src/lib.rs", "double", ["src/lib.rs"])]  # not helper/doubles: they are the tests


# ---------------------------------------------------------------- level 2


def test_replay_takes_small_commits_of_one_language(tmp_path, toy):
    r = _js_repo(tmp_path, python=True)
    (r / "src" / "math.js").write_text(MATH.replace("return x * 3;", "const y = x * 3;\n  return y;"))
    _commit(r, "Scale through a local")
    (r / "src" / "math.js").write_text((r / "src" / "math.js").read_text().replace("let t = 0;", "let t = 0; // sum"))
    (r / "calc" / "ops.py").write_text(PY_OPS + "\n\ndef half(x):\n    return x / 2\n")
    _commit(r, "Touch both")
    dropped: dict[str, int] = {}
    head = subprocess.run(["git", "-C", str(r), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    got = list(replay.candidates(r, head, dropped=dropped))
    assert dropped.get("not a small commit in one language") == 1
    assert [(x.files, x.functions, x.tests, x.language) for x in got] == [
        (["src/math.js"], ["scale"], ["test/math.test.js"], "toyjs")]


# ---------------------------------------------------------------- grading


def _task(repo: Path, file: str, language: str, patch: str = "") -> Task:
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    return Task(task_id="t1", instruction="fix", repo=str(repo), base_commit=head, reference_commit=head,
                test_command="node --test --test-reporter=tap test/math.test.js", start_patch=patch, timeout=300,
                meta={"source": "generated", "level": 1, "language": language, "file": file, "files": [file]})


def test_grader_puts_back_tests_manifests_and_configs_never_the_answer(tmp_path, toy):
    r = _js_repo(tmp_path)
    folder = mine.write_task(_task(r, "src/math.js", "toyjs"), tmp_path / "out", "patch")
    files = folder / "tests" / "files"
    for rel in ("package.json", "vite.config.js", "test/math.test.js", "test/plugin.test.js"):
        assert (files / rel).exists(), rel
    assert not (files / "src" / "math.js").exists()
    assert "inline()" in (folder / "tests" / "test.sh").read_text()
    assert read_task(folder).meta["language"] == "toyjs"
    py = mine.write_task(_task(r, "src/math.js", "python"), tmp_path / "py", "patch")
    assert not (py / "tests" / "files" / "package.json").exists()  # Python tasks: as before
    assert "inline()" not in (py / "tests" / "test.sh").read_text()


def test_grader_splices_a_rust_files_own_tests_back(tmp_path, toy):
    r = tmp_path / "crate"
    (r / "src").mkdir(parents=True)
    (r / "Cargo.toml").write_text('[package]\nname = "c"\nversion = "0.1.0"\n')
    ref = "pub fn double(x: i32) -> i32 {\n    x * 2\n}\n\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn t() {}\n}\n"
    (r / "src" / "lib.rs").write_text(ref)
    subprocess.run(["git", "init", "-q", str(r)], check=True)
    _commit(r, "Start")
    folder = mine.write_task(_task(r, "src/lib.rs", "toyrust"), tmp_path / "out", "patch")
    assert (folder / "tests" / "inline" / "src" / "lib.rs").read_text() == ref[ref.index("#[cfg(test)]"):]
    assert (folder / "tests" / "files" / "Cargo.toml").exists()
    app = tmp_path / "app"
    (app / "src").mkdir(parents=True)
    # an attempt that fixed the code and also emptied the test
    (app / "src" / "lib.rs").write_text("pub fn double(x: i32) -> i32 {\n    x + x\n}\n#[cfg(test)]\nmod tests {}\n")
    logs = tmp_path / "logs"
    sh = (folder / "tests" / "test.sh").read_text().replace("/logs/", f"{logs}/")
    sh = sh.replace("limit bash -c", "true ||")  # the splice is under test here, not cargo
    (folder / "tests" / "test.sh").write_text(sh)
    subprocess.run(["bash", str(folder / "tests" / "test.sh")], env={"APP_DIR": str(app), "PATH": "/usr/bin:/bin"},
                   check=True, capture_output=True)
    assert (app / "src" / "lib.rs").read_text() == "pub fn double(x: i32) -> i32 {\n    x + x\n}\n" + \
        ref[ref.index("#[cfg(test)]"):]


# ---------------------------------------------------------------- generate: dispatch and boxes


class _HostBoxes(synth._Boxes):
    """The container boxes' reading of runs, on scratch copies here: the dispatch under test, not Docker."""

    made: list[str] = []

    def __init__(self, repo, commit, cmd, adapter, n, timeout, say):
        from opentrain.data.workspace import export

        self.adapter = adapter
        root = Path(tempfile.mkdtemp(prefix="ot-hostbox-"))
        boxes = []
        for i in range(n):
            export(repo, commit, root / f"b{i}")
            boxes.append(root / f"b{i}")
        _HostBoxes.made.append(cmd)
        super().__init__(boxes, timeout)

    _passes = synth._DockerBoxes._passes
    _verdict = synth._DockerBoxes._verdict

    def _run(self, ws, cmd):
        p = subprocess.run(["bash", "-c", cmd], cwd=ws, capture_output=True, text=True, timeout=self.timeout)
        return p.returncode, p.stdout + p.stderr


@needs_node
def test_generate_makes_tasks_of_both_languages_in_one_repo(tmp_path, toy, monkeypatch):
    monkeypatch.setattr(synth, "_DockerBoxes", _HostBoxes)
    monkeypatch.setattr(synth, "test_command", lambda project, tests: f"{sys.executable} -m pytest -q "
                        "-p no:cacheprovider " + " ".join(tests))
    monkeypatch.setattr(synth, "PAIR_SHARE", 0.0)
    r = _js_repo(tmp_path, python=True)
    out = synth.generate(r, tmp_path / "out", limit=20, levels=(1,), per_function=2, workers=1, seed=2)
    tasks = [read_task(tmp_path / "out" / t) for t in out["kept"]]
    by = {t.meta["language"] for t in tasks}
    assert by == {"python", "toyjs"}, out
    js = [t for t in tasks if t.meta["language"] == "toyjs"]
    assert len(js) >= 3 and all(t.test_command.startswith("node --test") for t in js)
    assert all(t.meta["file"] == "src/math.js" and t.meta["caught_by"] for t in js)
    shown = [t for t in js if t.meta["knobs"]["error_shown"]]
    assert all("The failure:" in t.instruction for t in shown)
    assert not any(k.startswith("level 1: tests fail on clean code") for k in out["dropped"])


def test_without_docker_another_language_is_dropped_with_the_reason(tmp_path, toy, monkeypatch):
    real = shutil.which
    monkeypatch.setattr(synth.shutil, "which", lambda name, *a, **k: None if name == "docker" else real(name, *a, **k))
    said: list[str] = []
    out = synth.generate(_js_repo(tmp_path), tmp_path / "out", limit=5, levels=(1,), workers=1, say=said.append)
    assert not out["kept"]
    assert any("needs Docker" in k for k in out["dropped"]) and any("needs Docker" in s for s in said)
    assert not any(s.startswith("copying") for s in said)  # no Python tests: no venv copies made


@needs_docker
def test_container_boxes_check_in_the_tasks_image_and_keep_dependencies(tmp_path, toy, toy_images):
    r = _js_repo(tmp_path)
    head = subprocess.run(["git", "-C", str(r), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    cmd = ToyJS().test_command("", ["test/math.test.js"], lambda p: None)
    boxes = synth._DockerBoxes(str(r), head, cmd, ToyJS(), 1, 120)
    try:
        box = boxes.ids[0]
        boxes._exec(box, ["mkdir", "-p", "node_modules/keep", "target"])
        bug = next(b for b, _ in synth.bugs(r, head, seed=0) if b.function == "scale")
        c = boxes.check(1, bug, cmd)
        assert c.reason is None and c.fails == ["scale triples"] and c.messages, c
        assert c.patch.strip() and c.answer.strip()
        assert boxes._exec(box, ["test", "-d", "node_modules/keep"])[0] == 0
        assert boxes._exec(box, ["test", "-d", "target"])[0] == 0
        assert boxes._exec(box, ["git", "status", "--porcelain", "--untracked-files=no"])[1] == ""
        net = boxes._exec(box, ["bash", "-c", "getent hosts registry.npmjs.org"])[0]
        assert net != 0  # no network while checking
    finally:
        boxes.close()
    assert not boxes.ids


@needs_docker
def test_end_to_end_generated_tasks_grade_one_with_the_answer_and_zero_without(tmp_path, toy, toy_images):
    """Generate in Docker, then the task's own image and test.sh: the reference scores 1, doing nothing 0."""
    from opentrain.evals.harbor import materialize

    r = _js_repo(tmp_path)
    out = synth.generate(r, tmp_path / "out", limit=3, levels=(1,), per_function=1, workers=1, seed=0)
    assert len(out["kept"]) >= 3, out
    tid = out["kept"][0]
    task = materialize(tmp_path / "out" / tid, tmp_path / "built")
    image = f"opentrain-test-{tid.lower()}"
    subprocess.run(["docker", "build", "-q", "-t", image, str(task / "environment")], check=True, capture_output=True)
    try:
        def reward(solve: bool) -> str:
            # copied in, not mounted: the test's temp folder need not be shared with the Docker VM
            box = subprocess.run(["docker", "run", "-d", image, "sleep", "infinity"], capture_output=True, text=True,
                                 check=True).stdout.strip()
            try:
                for d in ("tests", "solution"):
                    subprocess.run(["docker", "cp", str(task / d), f"{box}:/{d}"], check=True, capture_output=True)
                script = ("bash /solution/solve.sh && " if solve else "") + "bash /tests/test.sh >/dev/null 2>&1; " \
                         "cat /logs/verifier/reward.txt"
                p = subprocess.run(["docker", "exec", box, "bash", "-c", script], capture_output=True, text=True,
                                   timeout=300)
                return p.stdout.strip() or p.stderr[-800:]
            finally:
                subprocess.run(["docker", "rm", "-f", box], capture_output=True)

        assert reward(True) == "1"
        assert reward(False) == "0"
    finally:
        subprocess.run(["docker", "rmi", "-f", image], capture_output=True)
