"""The data path, from a session to an accepted task: mine, certify, export.

Every test builds a real git repo and runs real verifiers (``python -m pytest`` in a worktree),
so the controls are exercised for what they are: running tests against known answers.
"""

from __future__ import annotations

import json
import shlex
import sys
from datetime import timedelta

import pytest
from conftest import T0, git, load_session

from opentrain.data import certify, mine
from opentrain.data.bench import yield_
from opentrain.data.export import export
from opentrain.data.tasks import Controls, HeldoutStore, Store, read_task, split_store
from opentrain.data.workspace import Verdict

PY = shlex.quote(sys.executable)
PYTEST = f"{PY} -m pytest -q"


def _session(writer, tmp_path, repo, *, sid="s1", command=PYTEST, start=0.0, text="make f return 2",
             files=("app.py",)):
    w = writer(str(repo), session_id=sid).prompt(start, text)
    for i, f in enumerate(files):
        w.call(start + 5 + i, f"e{i}", name="Edit", file_path=f"{repo}/{f}", old_string="1", new_string="2")
        w.result(start + 5.5 + i, f"e{i}")
    w.call(start + 20, "t", command=command).result(start + 25, "t", "3 passed").say(start + 30, "done")
    return load_session(w.write(tmp_path / "logs" / "proj" / f"{sid}.jsonl"))


def _commit(repo, files: dict[str, str], minutes: float = 5, msg: str = "work"):
    for rel, body in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body)
    git(repo, "add", ".")
    git(repo, "commit", "-qm", msg, when=T0 + timedelta(minutes=minutes))


def _state(tmp_path):
    d = tmp_path / "state" / ".opentrain"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _bugfix(repo):
    """The reference fixes f, adds g in a new module, and updates the tests to check both."""
    _commit(repo, {
        "app.py": "def f():\n    return 2\n",
        "util.py": "def g():\n    return 'g'\n",
        "tests/test_app.py": "from app import f\nfrom util import g\n\n"
                             "def test_f():\n    assert f() == 2\n\ndef test_g():\n    assert g() == 'g'\n",
    })


def _behaviour_fix(repo):
    """The reference makes f return 2; a test checks it (fails on an assertion before), another keeps passing."""
    _commit(repo, {
        "app.py": "def f():\n    return 2\n",
        "tests/test_app.py": "from app import f\n\ndef test_f():\n    assert f() == 2\n\n"
                             "def test_callable():\n    assert callable(f)\n",
    })


def test_bugfix_session_becomes_an_accepted_task(tmp_path, writer, repo):
    _bugfix(repo)
    v = yield_.judge(_session(writer, tmp_path, repo, command=f"cd {repo} && CI=1 {PYTEST} 2>&1 | tail -5",
                              files=("app.py", "util.py")))
    assert v.verified, v.row()
    state = _state(tmp_path)
    report = mine.mine_all([v], state)
    row = report["rows"][0]
    assert row["outcome"] == "accepted", row

    store = Store(state)
    task = store.get(row["task_id"])
    assert task.test_command == PYTEST
    assert task.test_files == ("tests/test_app.py",)
    assert task.instruction == "make f return 2\n\nThe tests will call these interfaces:\n- `util.g()`"
    assert task.created_at == T0.isoformat()
    c = store.controls(task.task_id)
    assert c.reference and not c.noop and c.wrong is False, c
    assert "withheld" in c.detail
    # the test file imports util.g, which does not exist before the change: the noop fails only at collection,
    # so the verifier checks that a name exists, not behaviour. Accepted for training, marked weak.
    assert c.fail_to_pass == ["tests/test_app.py::test_f", "tests/test_app.py::test_g"] and c.pass_to_pass == []
    assert "fail to import or collect" in c.weak and "weak:" in c.detail
    assert row["weak"] == c.weak and row["fail_to_pass"] == 2
    assert task.fail_to_pass == ("tests/test_app.py::test_f", "tests/test_app.py::test_g")

    folder = store.folder(task.task_id)
    for rel in ("task.toml", "instruction.md", "environment/Dockerfile", "tests/test.sh",
                "tests/files/tests/test_app.py", "solution/solution.patch", "solution/solve.sh"):
        assert (folder / rel).is_file(), rel
    patch = (folder / "solution" / "solution.patch").read_text()
    assert "util.py" in patch and "tests/test_app.py" not in patch
    assert task.task_id == mine.task_id(v)  # stable


def test_noop_passing_command_is_narrowed_to_the_changed_tests(tmp_path, writer, repo):
    _commit(repo, {"tests/test_other.py": "def test_other():\n    assert True\n"}, minutes=-30)
    _commit(repo, {"app.py": "def f():\n    return 2\n",
                   "tests/test_app.py": "from app import f\n\ndef test_f():\n    assert f() == 2\n"})
    v = yield_.judge(_session(writer, tmp_path, repo, command=f"{PYTEST} tests/test_other.py"))
    report = mine.mine_all([v], _state(tmp_path))
    row = report["rows"][0]
    assert row["outcome"] == "accepted", row
    assert row["narrowed_from"] == f"{PYTEST} tests/test_other.py"
    task = Store(_state(tmp_path)).get(row["task_id"])
    assert task.test_command == f"{PY} -m pytest -q tests/test_app.py"
    assert json.loads((Store(_state(tmp_path)).folder(task.task_id) / "meta.json").read_text())[
        "test_command_source"] == "narrowed"


def test_change_no_test_detects_is_rejected_with_reason(tmp_path, writer, repo):
    _commit(repo, {"app.py": "def f():\n    one = 1\n    return one\n"})
    v = yield_.judge(_session(writer, tmp_path, repo))
    report = mine.mine_all([v], _state(tmp_path))
    row = report["rows"][0]
    assert row["outcome"] == "rejected"
    assert row["reason"] == "controls failed: noop passes"
    assert Store(_state(tmp_path)).ids() == []


def test_a_comment_only_answer_is_rejected_before_any_test_runs(tmp_path, writer, repo):
    _commit(repo, {"app.py": "def f():\n    # one, as before\n    return 1\n"})
    v = yield_.judge(_session(writer, tmp_path, repo))
    row = mine.mine_all([v], _state(tmp_path))["rows"][0]
    assert (row["outcome"], row["reason"]) == ("rejected", "answer changes no behaviour")


def test_broken_environment_is_rejected_as_environment(tmp_path, writer, repo):
    _bugfix(repo)
    v = yield_.judge(_session(writer, tmp_path, repo, command="./.no-such-venv/bin/pytest -q"))
    assert v.verified
    row = mine.mine_all([v], _state(tmp_path))["rows"][0]
    assert row["outcome"] == "rejected"
    assert row["reason"] == "environment", row
    assert Store(_state(tmp_path)).ids() == []


def test_missing_third_party_module_is_environment_but_missing_repo_module_is_not():
    names = {"app", "util", "tests", "test_app"}
    third = Verdict(False, 2, 0.1, "E   ModuleNotFoundError: No module named 'numpy'\n1 error")
    ours = Verdict(False, 2, 0.1, "E   ModuleNotFoundError: No module named 'util'\n1 error")
    cannot = Verdict(False, 2, 0.1, "E   ImportError: cannot import name 'g' from 'app'")
    assert certify.classify(third, names).kind == "environment"
    assert certify.classify(ours, names).kind == "tests"
    assert certify.classify(cannot, names).kind == "tests"
    assert certify.classify(Verdict(False, None, 900, "", timed_out=True), names).kind == "environment"
    assert certify.classify(Verdict(False, 127, 0, "sh: pytest: command not found"), names).kind == "environment"
    assert certify.classify(Verdict(False, 1, 0, "FileNotFoundError: No such file or directory: 'x'"),
                            names).kind == "tests"


def test_env_failure_on_noop_is_not_a_valid_noop_failure(tmp_path, writer, repo):
    # The test command is a script the reference adds. At base the shell cannot find it: every
    # answer would fail that way, so the noop "failure" proves nothing about the verifier.
    (repo / "check.sh").write_text(f"#!/bin/sh\nexec {PYTEST}\n")
    (repo / "check.sh").chmod(0o755)
    _commit(repo, {"app.py": "def f():\n    return 2\n",
                   "tests/test_app.py": "from app import f\n\ndef test_f():\n    assert f() == 2\n"})
    v = yield_.judge(_session(writer, tmp_path, repo, command="./check.sh # runs pytest"))
    c = certify.certify(mine.mine(v, tmp_path / "built"))
    assert c.reference and not c.valid
    assert c.detail.startswith("environment: noop"), c.detail


def test_known_wrong_rule():
    two_files = (
        "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x\n+y\n"
        "diff --git a/b.py b/b.py\n--- a/b.py\n+++ b/b.py\n@@ -1 +1,3 @@\n-x\n+y\n+z\n+w\n"
    )
    patch, what = certify.known_wrong(two_files)
    assert what == "withheld b.py" and "b.py" not in patch and "a.py" in patch
    one_hunk = "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x\n+y\n"
    assert certify.known_wrong(one_hunk) is None
    doc_and_code = one_hunk + "diff --git a/README.md b/README.md\n--- a/README.md\n+++ b/README.md\n@@ -1 +1 @@\n-a\n+b\n"
    assert certify.known_wrong(doc_and_code)[1] == "withheld a.py"


@pytest.mark.parametrize("raw,cwd,expected", [
    ("cd /r/w && source .venv/bin/activate && CI=1 PYTHONPATH=src timeout 60 pytest -q 2>&1 | tail", "/x",
     "PYTHONPATH=src pytest -q"),
    ("cd /r/w/web && npm test", "/x", "cd web && npm test"),
    ("pytest /r/w/tests/test_a.py; echo done", "/r/w/pkg", "cd pkg && pytest ../tests/test_a.py"),
    ("/r/w/.venv/bin/pytest -x", "/r/w", "/r/w/.venv/bin/pytest -x"),
    ("go test ./... || true", "/r/w/svc", "cd svc && go test ./..."),
    ("ls -la", "/r/w", None),
])
def test_normalize_command(raw, cwd, expected):
    assert mine.normalize_command(raw, cwd, ["/r/w"]) == expected


def test_narrow_command():
    assert mine.narrow_command("cd sub && python -m pytest -q tests/x.py", ("sub/tests/test_n.py",)) == \
        "cd sub && python -m pytest -q tests/test_n.py"
    assert mine.narrow_command("npm test", ("src/a.test.ts",)) == "npm test -- src/a.test.ts"
    assert mine.narrow_command("go test ./...", ("pkg/a_test.go",)) == "go test ./pkg"
    assert mine.narrow_command("make test", ("tests/test_a.py",)) is None


def test_infer_command_for_sessions_that_never_ran_tests(repo):
    head = git(repo, "rev-parse", "HEAD")
    assert mine.infer_command(str(repo), head) == "python3 -m pytest -q"


def test_mine_all_survives_bad_sessions(tmp_path, writer, repo, monkeypatch):
    _bugfix(repo)
    good = yield_.judge(_session(writer, tmp_path, repo, sid="good", files=("app.py", "util.py")))
    bad_ref = yield_.judge(_session(writer, tmp_path, repo, sid="badref"))
    bad_ref.repo = type(bad_ref.repo)(bad_ref.repo.root, bad_ref.repo.base_commit, True, "0" * 40)
    boom = yield_.judge(_session(writer, tmp_path, repo, sid="boom"))
    chat = yield_.judge(load_session(writer(str(repo), session_id="chat").prompt(0, "hi").say(1, "hello")
                                     .write(tmp_path / "chat.jsonl")))
    real = mine.mine_one

    def flaky(v, state, timeout=900):
        if v.session.session_id == "boom":
            raise RuntimeError("disk on fire")
        return real(v, state, timeout)

    monkeypatch.setattr(mine, "mine_one", flaky)
    report = mine.mine_all([bad_ref, boom, chat, good], _state(tmp_path))
    by = {r["session_id"]: r for r in report["rows"]}
    assert by["good"]["outcome"] == "accepted"
    assert by["badref"]["outcome"] == "rejected" and by["badref"]["reason"] == "git error"
    assert by["boom"]["reason"] == "error" and "disk on fire" in by["boom"]["detail"]
    assert by["chat"]["outcome"] == "skipped" and by["chat"]["reason"] == "no code changed"
    assert report["accepted"] == 1 and report["sessions"] == 4


def test_export_leaves_heldout_out_by_default(tmp_path, writer, repo):
    state = _state(tmp_path)
    _commit(repo, {"app.py": "def f():\n    return 2\n"})
    first = mine.mine(yield_.judge(_session(writer, tmp_path, repo, sid="early")), tmp_path / "b")
    day = 24 * 3600
    _commit(repo, {"app.py": "def f():\n    return 3\n"}, minutes=24 * 60 + 5)
    late = _session(writer, tmp_path, repo, sid="late", start=day, text="SECRET held-out ask: return 3")
    second = mine.mine(yield_.judge(late), tmp_path / "b")
    ok = Controls(True, False)
    for f in (first, second):
        Store(state).add(f, ok)
    split_store(state, 0.5)
    held_id = read_task(second).task_id
    assert HeldoutStore(state).ids() == [held_id]
    (state / "data").mkdir()
    (state / "data" / "train.jsonl").write_text('{"messages": []}\n{"messages": []}\n')
    (state / "data" / "manifest.json").write_text(json.dumps({"tasks": [{"task_id": read_task(first).task_id}]}))

    stale = tmp_path / "stale-export"
    (state / "data" / "manifest.json").write_text(json.dumps({"tasks": [{"task_id": held_id}]}))
    assert export(state, stale)["counts"]["train_skipped"].startswith("stale")
    assert not (stale / "train.jsonl").exists()
    (state / "data" / "manifest.json").write_text(json.dumps({"tasks": [{"task_id": read_task(first).task_id}]}))

    out = tmp_path / "export"
    m = export(state, out)
    assert m["counts"] == {"tasks": 1, "heldout_withheld": 1, "heldout_exported": 0, "train_records": 2}
    assert json.loads((out / "manifest.json").read_text())["opentrain"]
    assert not (out / "evals.jsonl").exists() and not (out / "heldout").exists()
    assert all("SECRET" not in p.read_text(errors="ignore") for p in out.rglob("*") if p.is_file())
    assert m["files"]["train.jsonl"] and m["tasks"][0]["digest"]

    m2 = export(state, out, include_heldout=True)  # re-export over an earlier export is allowed
    evals = [json.loads(line) for line in (out / "evals.jsonl").read_text().splitlines()]
    assert evals[0]["task_id"] == held_id and "SECRET" in evals[0]["instruction"]
    assert m2["counts"]["heldout_exported"] == 1 and (out / "heldout" / held_id / "task.toml").is_file()

    stranger = tmp_path / "not-empty"
    stranger.mkdir()
    (stranger / "keep.txt").write_text("mine")
    with pytest.raises(ValueError):
        export(state, stranger)


def test_the_mining_step_builds_verified_tasks_and_seals_part_of_them(tmp_path, writer, repo, monkeypatch):
    from opentrain.data.traces.readers import claude_code
    from opentrain.evals import runners
    from opentrain.kernel import trainfile
    from opentrain.kernel.record import RunRecord
    from opentrain.kernel.state import ensure

    monkeypatch.setattr(claude_code, "roots", lambda: [tmp_path / "logs"])

    _behaviour_fix(repo)
    _session(writer, tmp_path, repo)
    state = ensure(tmp_path / "state")
    run = RunRecord(state).open("test", {})
    lines: list[str] = []
    out = runners.mine_step(state, trainfile.parse("heldout  40%"), run, lines.append, sources=["claude-code"])
    assert out["report"]["accepted"] == 1 and len(out["heldout"]) == 1  # one task: the split holds it out
    assert any("1 new tasks (1 sealed)" in x for x in lines), lines
    assert any("verifiers: 1 graded per test (F2P 1, P2P 1), 0 by exit code; 0 weak" in x for x in lines), lines
    export(state, tmp_path / "out")


def _stored(state, tid, repo="/elsewhere/api", day=1, sealed=False, source="commit-0123456789ab"):
    """A task an earlier job put in the store (from a repo's history unless ``source`` says otherwise)."""
    from opentrain.data.tasks import Task, task_toml

    t = Task(tid, "do it", repo, "a" * 40, "b" * 40, "pytest -q", ("tests/test_x.py",), source_session=source,
             created_at=(T0 + timedelta(days=day)).isoformat())
    f = state.parent / "build" / tid
    f.mkdir(parents=True)
    (f / "task.toml").write_text(task_toml(t))
    (f / "instruction.md").write_text(t.instruction)
    (HeldoutStore(state) if sealed else Store(state)).add(f, Controls(True, False))


def test_the_mining_step_counts_this_runs_work_not_the_whole_store(tmp_path, writer, repo, monkeypatch):
    """Tasks earlier jobs mined from commits are store totals, never this run's results; every line reaches
    ``say`` as it happens, and progress follows sessions judged, then tasks certified."""
    from opentrain.data.traces.readers import claude_code
    from opentrain.evals import runners
    from opentrain.kernel import trainfile
    from opentrain.kernel.record import RunRecord
    from opentrain.kernel.state import ensure

    monkeypatch.setattr(claude_code, "roots", lambda: [tmp_path / "logs"])
    _bugfix(repo)
    _session(writer, tmp_path, repo, files=("app.py", "util.py"))
    _session(writer, tmp_path, repo, sid="s2", command="ls", text="what is here")  # never ran tests: skipped
    state = ensure(tmp_path / "state")
    for i in range(4):
        _stored(state, f"old-{i}", day=i, sealed=i == 3)
    run = RunRecord(state).open("test", {})
    lines: list[str] = []
    steps: list[tuple] = []
    out = runners.mine_step(state, trainfile.parse("heldout  40%"), run, lines.append, sources=["claude-code"],
                            progress=lambda f, d: steps.append((f, d)))
    # one task from one session in its repo: too few to seal any (a repo needs two)
    assert len(out["new"]) == 1 and out["new_sealed"] == []
    this_run = next(x for x in lines if x.startswith("This run:"))
    assert "1 new tasks (0 sealed)" in this_run and "0 rejected" in this_run
    assert any("1 of 2 sessions skipped" in x for x in lines), lines
    assert any(x.startswith("  session s1") and "accepted" in x for x in lines), lines
    store = next(x for x in lines if x.startswith("Store:"))
    assert out["store"]["training"] + out["store"]["sealed"] == 5
    assert "commit" in store and "session" in store
    assert out["store"]["by_source"]["sealed"].get("commit", 0) >= 1
    assert out["store"]["by_repo"][repo.name] == {"sealed": 0, "training": 1}
    details = [d for _, d in steps if d]
    assert "judged 2/2 sessions" in details and details[-1] == "certified 1/1 tasks"
    fractions = [f for f, _ in steps if f is not None]
    assert fractions == sorted(fractions) and fractions[-1] == 1.0


def test_subshell_cd_is_kept_in_the_command():
    from opentrain.data.mine import normalize_command

    assert normalize_command("(cd web && npx vitest run)", "/r", ["/r"]) == "cd web && npx vitest run"
    assert normalize_command("pnpm test", "/r/web", ["/r"]) == "cd web && pnpm test"


def test_instruction_takes_only_the_prompts_before_the_work_began():
    from opentrain.data.mine import compose_instruction

    asks = ["look into the parser", "it should accept tabs", "no, the bug is in split_line: use \\s+"]
    text, src = compose_instruction(asks, "x", before_work=2)
    assert src == "2 prompts before the work began" and text.index("parser") < text.index("tabs")
    assert "split_line" not in text  # a correction made after the work began can carry the answer
    assert compose_instruction(asks, "x") == ("look into the parser", "first prompt")  # unknown: the first only
    assert compose_instruction(["only one"], "only one") == ("only one", "first prompt")


def test_prompts_before_work_counts_until_the_first_file_change():
    from datetime import UTC, datetime

    from opentrain.data.sessions.from_traces import from_trace, prompts_before_work
    from opentrain.data.traces import Step, ToolUse, Trace

    at = datetime(2026, 12, 4, tzinfo=UTC)
    edit = ToolUse("1", "Edit", "edit", {"file_path": "/r/a.py", "old_string": "x", "new_string": "y"})
    tr = Trace("t", "claude-code", "/p", "/r", at, at, steps=[
        Step("user", "look into the parser", at=at), Step("user", "it should accept tabs", at=at),
        Step("agent", "reading", tools=[ToolUse("0", "Read", "read", {"file_path": "/r/a.py"})], at=at),
        Step("agent", "fixing", tools=[edit], at=at), Step("user", "no, the bug is in split_line", at=at)])
    assert prompts_before_work(tr) == 2
    assert from_trace(tr).extra["prompts_before_work"] == 2


# ---------------------------------------------------------------- every agent's sessions, not only Claude Code's

_AGENT_ENV = [
    "CLAUDE_CONFIG_DIR", "CODEX_HOME", "GEMINI_CLI_HOME", "XDG_DATA_HOME", "XDG_CONFIG_HOME", "OPENCODE_DIR",
    "PI_CODING_AGENT_DIR", "PI_CODING_AGENT_SESSION_DIR", "CLINE_DIR", "COPILOT_HOME", "CURSOR_CONFIG_DIR",
    "AIDER_CHAT_HISTORY_FILE",
]  # fmt: skip


@pytest.fixture
def agent_home(tmp_path, monkeypatch):
    """An empty home, so the readers find only the logs a test writes."""
    h = tmp_path / "home"
    h.mkdir()
    monkeypatch.setenv("HOME", str(h))
    for var in _AGENT_ENV:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(h / ".config"))
    return h


def _patch(rel: str, old: str, new: str) -> str:
    return f"*** Begin Patch\n*** Update File: {rel}\n@@\n-{old}\n+{new}\n*** End Patch"


def test_codex_session_becomes_an_accepted_task(tmp_path, repo, agent_home):
    """A Codex rollout (relative apply_patch paths, a shell run with its own workdir) is found by the
    mining step with no source named, judged and built into a task like a Claude Code session."""
    from conftest import at

    from opentrain.evals import runners
    from opentrain.kernel import trainfile
    from opentrain.kernel.record import RunRecord
    from opentrain.kernel.state import ensure

    _bugfix(repo)

    def ri(t, payload):
        return {"timestamp": at(t), "type": "response_item", "payload": payload}

    def call(t, cid, name, args):
        return ri(t, {"type": "function_call", "name": name, "call_id": cid, "arguments": json.dumps(args)})

    def out(t, cid, text):
        return ri(t, {"type": "function_call_output", "call_id": cid, "output": text})

    records = [
        {"timestamp": at(0), "type": "session_meta",
         "payload": {"id": "0199c0de-codex", "cwd": str(repo), "git": {"branch": "main"}}},
        {"timestamp": at(0), "type": "turn_context", "payload": {"cwd": str(repo), "model": "gpt-5-codex"}},
        ri(1, {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "make f return 2"}]}),
        call(5, "p1", "apply_patch", {"input": _patch("app.py", "    return 1", "    return 2")}),
        out(6, "p1", "Success. Updated the following files:\nM app.py"),
        call(7, "p2", "apply_patch", {"input": _patch("util.py", "", "def g():")}),
        out(8, "p2", "Success."),
        call(20, "t", "exec_command", {"cmd": PYTEST, "workdir": str(repo)}),
        out(25, "t", "Process exited with code 0\nOutput:\n3 passed"),
        ri(30, {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "done"}]}),
    ]  # fmt: skip
    log = agent_home / ".codex" / "sessions" / "2026" / "11" / "01" / "rollout-2026-11-01T10-00-00-codex.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text("".join(json.dumps(r) + "\n" for r in records))

    state = ensure(tmp_path / "state")
    run = RunRecord(state).open("test", {})
    lines: list[str] = []
    result = runners.mine_step(state, trainfile.parse("heldout  40%"), run, lines.append)
    assert any("1 codex" in x for x in lines), lines
    row = result["report"]["rows"][0]
    assert row["outcome"] == "accepted", row
    # the newest task, but its tests import util.g, which does not exist before the change: a weak verifier
    # trains and is never sealed
    assert row["weak"] and result["heldout"] == []
    folder = Store(state).folder(row["task_id"])
    assert (folder / "instruction.md").read_text().startswith("make f return 2\n\nThe tests will call these interfaces:")


def test_opencode_session_becomes_an_accepted_task(tmp_path, repo, agent_home):
    """An opencode session in its SQLite store: folder from the project, tools with their own times."""
    import sqlite3

    from opentrain.data.sessions.from_traces import load_all

    _bugfix(repo)
    ms = lambda s: int((T0 + timedelta(seconds=s)).timestamp() * 1000)  # noqa: E731
    root = agent_home / ".local" / "share" / "opencode"
    root.mkdir(parents=True)
    con = sqlite3.connect(root / "opencode.db")
    con.executescript("""
        create table project (id text primary key, worktree text);
        create table session (id text primary key, project_id text, title text, time_created int, time_updated int);
        create table message (id text primary key, session_id text, time_created int, time_updated int, data text);
        create table part (id text primary key, message_id text, session_id text, time_created int, data text);
    """)
    con.execute("insert into project values ('p1', ?)", (str(repo),))
    con.execute("insert into session values ('ses1', 'p1', 'fix f', ?, ?)", (ms(0), ms(30)))
    for mid, t, data in (("m1", 0, {"role": "user"}), ("m2", 2, {"role": "assistant", "modelID": "glm-x"})):
        data["time"] = {"created": ms(t)}
        con.execute("insert into message values (?, 'ses1', ?, ?, ?)", (mid, ms(t), ms(t), json.dumps(data)))

    def tool(cid, name, inp, output, start, end, meta=None):
        return {"type": "tool", "tool": name, "callID": cid,
                "state": {"status": "completed", "input": inp, "output": output, "metadata": meta or {},
                          "time": {"start": ms(start), "end": ms(end)}}}

    parts = [
        ("a", "m1", {"type": "text", "text": "make f return 2"}),
        ("b", "m2", tool("e1", "edit", {"filePath": f"{repo}/app.py", "oldString": "1", "newString": "2"}, "", 5, 6)),
        ("c", "m2", tool("e2", "write", {"filePath": f"{repo}/util.py", "content": "def g():\n"}, "", 7, 8)),
        ("d", "m2", tool("t", "bash", {"command": PYTEST}, "3 passed", 20, 25, {"exit": 0})),
        ("e", "m2", {"type": "text", "text": "done"}),
    ]  # fmt: skip
    for i, (pid, mid, data) in enumerate(parts):
        con.execute("insert into part values (?, ?, 'ses1', ?, ?)", (pid, mid, i, json.dumps(data)))
    con.commit()
    con.close()

    sessions, _ = load_all(["opencode"])
    assert [s.agent for s in sessions] == ["opencode"]
    s = sessions[0]
    assert s.cwd == str(repo) and s.prompts == ["make f return 2"]
    assert s.files_edited == [f"{repo}/app.py", f"{repo}/util.py"]
    assert [t.outcome for t in s.test_runs] == ["pass"]
    v = yield_.judge(s, yield_.known_repos(sessions, []))
    assert v.verified, v.row()
    row = mine.mine_all([v], _state(tmp_path))["rows"][0]
    assert row["outcome"] == "accepted", row


def test_opentrain_own_runs_are_not_mined(tmp_path, writer, agent_home):
    from opentrain.data.sessions.from_traces import load_all

    w = writer("/r").prompt(0, "You are grading one answer. ...").say(1, "8/10")
    w.write(agent_home / ".claude" / "projects" / "p" / "own.jsonl")
    sessions, skipped = load_all(["claude-code"])
    assert sessions == [] and [why for _, why in skipped] == ["OpenTrain's own run"]


def test_interface_hints_include_new_imported_signatures_without_bodies(repo):
    from opentrain.recipes.data.interfaces import required_interfaces

    base = git(repo, 'rev-parse', 'HEAD').strip()
    _commit(repo, {
        'util.py': 'def sanitize(value: str, *, strict: bool = False) -> str:\n    return value.replace("secret", "")\n',
        'tests/test_new.py': 'from util import sanitize\ndef test_new():\n    assert sanitize("hi") == "hi"\n',
    })
    reference = git(repo, 'rev-parse', 'HEAD').strip()
    hints = required_interfaces(str(repo), base, reference, ['tests/test_new.py'])
    assert 'util.sanitize(value: str, *, strict: bool=...)' in hints
    assert 'replace' not in hints and 'secret' not in hints


def _linked_task(tmp_path, repo, prompt: str, request: int = 0):
    """A task from a commit, sealed, and an imported session whose request wrote that commit's code."""
    from opentrain.data.tasks import Task, task_toml

    base = git(repo, 'rev-parse', 'HEAD').strip()
    body = 'def greet_user(name):\n    cleaned = name.strip()\n    greeting = "Hello " + cleaned\n    return greeting\n'
    _commit(repo, {'greetings.py': body, 'tests/test_greetings.py': 'from greetings import greet_user\n'})
    reference = git(repo, 'rev-parse', 'HEAD').strip()
    state = _state(tmp_path)
    task = Task('linked', 'commit message fallback', str(repo), base, reference, 'pytest',
                test_files=('tests/test_greetings.py',), source_session='commit-' + reference[:12],
                instruction_source='commit')
    folder = state / 'source'
    folder.mkdir()
    (folder / 'task.toml').write_text(task_toml(task))
    (folder / 'instruction.md').write_text(task.instruction)
    (folder / 'meta.json').write_text('{"instruction_source": "commit message"}')
    HeldoutStore(state).add(folder, Controls(True, False))
    traces = state / 'traces'
    traces.mkdir()
    row = {'messages': [{'role': 'system', 'content': 's'},
                        {'role': 'user', 'content': prompt},
                        {'role': 'assistant', 'content': '', 'tool_calls': [{'function': {'name': 'write',
                            'arguments': json.dumps({'path': 'greetings.py', 'content': body})}}]}],
           'meta': {'kind': 'session', 'trace': 'real-session', 'repo': str(repo),
                    'requests': [{'start': 1, 'end': 3, 'key': f'real-session:{request}', 'request': request}]}}
    (traces / 'sessions.jsonl').write_text(json.dumps(row) + '\n')
    return state


def test_commit_instruction_becomes_the_linked_request_and_seals_its_session(tmp_path, repo):
    from opentrain.data.history import link_session_instruction
    from opentrain.kernel.tools import coding

    state = _linked_task(tmp_path, repo, 'Please add a greeting that trims the name. token sk-ant-api03-'
                         + 'x' * 40)
    result = link_session_instruction(state, 'linked')
    assert result['linked_sessions'] == ['real-session'] and result['session_words'] == 'used as the instruction'
    task = HeldoutStore(state).get('linked')
    # the person's own request, verbatim and scrubbed, in place of the commit message (no model in between)
    assert task.instruction.startswith('Please add a greeting that trims the name.')
    assert 'commit message fallback' not in task.instruction and 'sk-ant-api03' not in task.instruction
    assert '`greetings.greet_user(name)`' in task.instruction  # what the hidden tests call is still said
    assert task.instruction_source == 'session' and task.meta['instruction_source'] == 'session request'
    ctx = type('Ctx', (), {'project': type('Project', (), {'state': state})()})()
    assert 'real-session' in coding._sealed_sessions(ctx)


def test_a_linked_follow_up_that_leans_on_the_chat_keeps_the_commit_message(tmp_path, repo):
    from opentrain.data.history import link_session_instruction

    state = _linked_task(tmp_path, repo, 'no so why was it so slow? can you go deep into it?', request=4)
    result = link_session_instruction(state, 'linked')
    assert result['linked_sessions'] == ['real-session']  # still linked: the eval pick keeps it apart
    assert result['session_words'].startswith('not used, kept the commit message: every linked request leans')
    task = HeldoutStore(state).get('linked')
    assert task.instruction == 'commit message fallback' and task.instruction_source == 'commit'


def test_a_task_mined_from_a_session_says_its_instruction_is_the_session(tmp_path, writer, repo):
    _bugfix(repo)
    v = yield_.judge(_session(writer, tmp_path, repo))
    state = _state(tmp_path)
    row = mine.mine_all([v], state)["rows"][0]
    assert row["outcome"] == "accepted", row
    assert Store(state).get(row["task_id"]).instruction_source == "session"


def test_stored_instruction_names_the_new_interfaces_the_tests_call(tmp_path, writer, repo):
    _bugfix(repo)  # the tests import g from a module that did not exist when the work began
    v = yield_.judge(_session(writer, tmp_path, repo, files=("app.py", "util.py")))
    state = _state(tmp_path)
    row = mine.mine_all([v], state)["rows"][0]
    assert row["outcome"] == "accepted", row
    text = Store(state).get(row["task_id"]).instruction
    assert text.startswith("make f return 2") and "`util.g()`" in text


def test_the_mining_job_streams_its_lines_and_progress_to_the_job(tmp_path, monkeypatch):
    """Each line the miner says reaches the job's log while it runs, not only in the result at the end."""
    import threading
    from types import SimpleNamespace

    from opentrain.evals import runners
    from opentrain.kernel import trainfile
    from opentrain.kernel.jobs import JobContext
    from opentrain.kernel.state import ensure
    from opentrain.kernel.tools import train
    from opentrain.recipes.service import RunService

    state = ensure(tmp_path / "state")
    srv = RunService(state, "trainer", None, trainfile.parse("heldout  40%"))
    seen: list[list[str]] = []

    class Jobs:
        def __init__(self):
            self.lines, self.patches, self.done = [], [], threading.Event()
            self.store = SimpleNamespace(update=lambda kind, jid, patch: self.patches.append(patch))

        def append_log(self, _id, line, own=False):
            self.lines.append(line)

        def start_local(self, sid, kind, title, fn, **kw):
            def run():
                self.result = kw["summarize"](fn(JobContext(self, "job_m")))
                self.done.set()
            threading.Thread(target=run, daemon=True).start()
            return {"id": "job_m"}

    jobs = Jobs()

    def fake_step(state_, tf, run, say, include_repairable=False, progress=None, **_):
        say("Found       2 sessions (claude-code 2) in 1 folders")
        seen.append(list(jobs.lines))  # already in the job's log while the step is still running
        progress(0.5, "certified 1/2 tasks")
        return {"train": [], "heldout": [], "new": [], "new_sealed": [], "rejected": {}, "skipped": {"no tests run": 2},
                "store": {"training": 0, "sealed": 0, "by_source": {"training": {}, "sealed": {}}, "by_repo": {}},
                "split": {}, "report": {"sessions": 2, "kept": 0, "rejected": 0, "skipped": 2, "rows": []}}

    monkeypatch.setattr(runners, "mine_step", fake_step)
    monkeypatch.setattr(train, "_server", lambda ctx: srv)
    monkeypatch.setattr(train, "_sft_ready_alongside", lambda ctx: "")
    ctx = SimpleNamespace(project=SimpleNamespace(state=state, services={"jobs": jobs}), session_id="s")
    train.tasks_mine(ctx)
    assert jobs.done.wait(10)
    assert seen == [["Found       2 sessions (claude-code 2) in 1 folders"]]
    assert {"progress": 0.5, "detail": "certified 1/2 tasks"} in jobs.patches
    assert "This run: 0 new tasks (0 sealed) from 2 sessions" in jobs.result and "2 sessions skipped" in jobs.result
