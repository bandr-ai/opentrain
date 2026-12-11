"""The checks before an eval come before the model, and are never counted as its attempts.

Dec 10: scoring the base started the L40S, then ran 15 minutes of container checks that never call it.
The agent read "no prompts in the server log" as a network fault and cancelled twice ($0.81, no score),
and the "do nothing" check's expected failures were reported as "0/20 graded attempts passed"."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest
from conftest import T0, git

from opentrain.data.tasks import Controls, HeldoutStore, Task, task_toml
from opentrain.evals import harbor
from opentrain.evals.evaluator import Evaluator
from opentrain.kernel import trainfile
from opentrain.kernel.progress import observing, reporting


def _sealed(tmp_path, n=3):
    state, repo = tmp_path / "s", tmp_path / "r"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    git(repo, "config", "user.email", "t@e.com")
    git(repo, "config", "user.name", "t")
    (repo / "a").write_text("x")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "base", when=T0)
    base = git(repo, "rev-parse", "HEAD")
    for i in range(n):
        t = Task(f"h{i}", "x", str(repo), base, base, "false", created_at="2026-11-01T00:00:00+00:00")
        f = tmp_path / "b" / f"h{i}"
        f.mkdir(parents=True)
        (f / "task.toml").write_text(task_toml(t))
        (f / "instruction.md").write_text("x")
        HeldoutStore(state).add(f, Controls(True, False))
    return state


def test_checks_run_once_say_their_phase_and_are_not_attempts(tmp_path, monkeypatch):
    from opentrain.kernel.progress import event

    state = _sealed(tmp_path)
    calls = []

    def prove(folders, **kw):
        calls.append(len(folders))
        event({"event": "begin", "tasks": [f.name for f in folders], "n": 1, "sealed": True})  # as harbor.run does
        return {f.name: SimpleNamespace(ok=True, reference=True, noop=False) for f in folders}

    monkeypatch.setattr(harbor, "prove", prove)
    seen, lines = [], []
    ev = Evaluator(state, 3, where="docker")
    with observing(seen.append), reporting(lines.append):
        known = ev.check_tasks()
        ev.check_tasks()  # saved: not run again
    assert calls == [3]
    assert seen == []  # the checks' trials never reach the job's attempt record
    assert all(v["ok"] for v in known.values()) and len(known) == 3
    assert any("No model is called" in line for line in lines)


def test_the_base_is_served_only_after_the_checks(tmp_path, monkeypatch):
    from opentrain.recipes.service import RunService

    order = []
    monkeypatch.setattr(Evaluator, "check_tasks", lambda self, *a, **k: order.append("checks") or {})

    def serve(self):
        order.append("model")
        raise RuntimeError("stop here")

    monkeypatch.setattr(RunService, "_base_runner", serve)
    tf = dataclasses.replace(trainfile.parse(trainfile.default_text()), trainer="modal")
    state = tmp_path / ".opentrain"
    state.mkdir()
    with pytest.raises(RuntimeError):
        RunService(state, "t", None, tf)._scores("base")
    assert order == ["checks", "model"]


def test_a_check_that_did_not_run_is_not_saved_and_runs_again(tmp_path, monkeypatch):
    """Dec 11: image builds that timed out under load were saved as failures for good, so every later score
    of the same sealed set refused. A run that never happened is checked again next time."""
    state = _sealed(tmp_path)
    calls = []

    def prove(folders, **kw):
        calls.append(sorted(f.name for f in folders))
        first = len(calls) == 1
        return {f.name: harbor.Proof(reference=None if first and f.name == "h0" else True,
                                     noop=None if first and f.name == "h0" else (f.name == "h1"))
                for f in folders}

    monkeypatch.setattr(harbor, "prove", prove)
    ev = Evaluator(state, 3, where="docker")
    known = ev.check_tasks()
    assert sorted(v["why"] for v in known.values()) == ["", "did not run", "doing nothing passes"]
    known = Evaluator(state, 3, where="docker").check_tasks()
    assert calls == [["h0", "h1", "h2"], ["h0"]]  # the timeout again, the real failure not
    assert sorted(v["ok"] for v in known.values()) == [False, True, True]
