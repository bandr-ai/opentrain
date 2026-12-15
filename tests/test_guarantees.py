"""The guarantees OpenTrain makes, each pinned by the failure an adversarial review found."""

from __future__ import annotations

import dataclasses
import json
import sys
from datetime import timedelta

import pytest
from conftest import T0, git

from opentrain.data import workspace
from opentrain.data.tasks import Controls, HeldoutStore, Store, Task, split_store, task_toml
from opentrain.evals import gate
from opentrain.evals.evaluator import EvalBroken, Evaluator
from opentrain.evals.registry import Registry
from opentrain.kernel import trainfile
from opentrain.kernel.budget import BudgetExceeded, Ledger
from opentrain.kernel.plugs import Attempt

S = gate.Score


# ------------------------------------------------------------------ gate


def test_gate_rejects_a_baseline_that_never_saw_the_new_heldout_tasks():
    cur = [S("a", True, 100), S("b", True, 100)]
    cand = [S("a", True, 10), S("b", True, 10)] + [S(f"n{i}", False, 5) for i in range(8)]
    d = gate.decide(cur, cand, "speed")
    assert not d.promote and "re-score" in d.reasons[0]


def test_gate_medians_use_only_tasks_measured_on_both_sides():
    cur = [S("a", True, 10), S("b", True, 100)]
    cand = [S("a", True, 9), S("b", True, None)]  # the slow one went unmeasured
    d = gate.decide(cur, cand, "speed")
    assert d.summary["median_seconds"] == 9 and d.summary["current_median_seconds"] == 10


def test_gate_treats_zero_tokens_as_unreported():
    cur = [S("a", True, tokens=5000)]
    cand = [S("a", True, tokens=0)]
    assert not gate.decide(cur, cand, "cost").promote


def test_gate_refuses_a_candidate_that_could_not_run_tasks_the_baseline_was_scored_on():
    cur = [S("a", False), S("b", False), S("c", True)]
    cand = [S("a", True), S("b", True), S("c", False, graded=False)]  # dropping c would hide a broken candidate
    d = gate.decide(cur, cand, "quality")
    assert not d.promote and d.summary["ungraded_for_candidate"] == ["c"] and "could not be run" in d.reasons[0]


def test_gate_fix_counts_an_unscored_flagged_task_as_failing():
    assert not gate.decide([S("a", True)], [S("a", True)], "fix", flagged=["gone"]).promote


# ------------------------------------------------------------------ registry and serving pin


def test_regating_a_promoted_version_keeps_its_history(tmp_path):
    reg = Registry(tmp_path)
    v1 = reg.add(run_id="r", base_model="m", backend="fake", checkpoint="c")
    reg.promote(v1.version, "first")
    reg.record_gate(v1.version, "rejected: whatever", {"pass_rate": 0})
    assert reg.get("v1").decision == "promoted" and reg.get("v1").scores == {"pass_rate": 0}


def test_promote_and_revert_clear_a_serving_pin(tmp_path):
    from opentrain.serve.serving import live_version, use_version

    reg = Registry(tmp_path)
    for _ in range(3):
        reg.add(run_id="r", base_model="m", backend="fake", checkpoint="c")
    reg.promote("v1", "x")
    use_version(tmp_path, "v1")
    reg.promote("v2", "better")
    assert live_version(tmp_path) == "v2"
    use_version(tmp_path, "v3")
    reg.revert("live drop")
    assert live_version(tmp_path) == "v1"


# ------------------------------------------------------------------ held-out isolation


def _folder(tmp_path, tid, created, session=None):
    t = Task(tid, "x", "/r", "a" * 40, "b" * 40, "true", (), created_at=created, source_session=session)
    f = tmp_path / "b" / tid
    f.mkdir(parents=True)
    (f / "task.toml").write_text(task_toml(t))
    (f / "instruction.md").write_text("x")
    return f


def test_a_task_a_model_has_seen_is_never_moved_into_heldout(tmp_path):
    state = tmp_path / "s"
    store = Store(state)
    for i in range(10):
        store.add(_folder(tmp_path, f"t{i}", f"2026-11-{i + 1:02d}T00:00:00+00:00"), Controls(True, False))
    (state / "attempts" / "t6").mkdir(parents=True)  # t6 was sampled
    r = split_store(state, 0.4)
    assert "t6" not in HeldoutStore(state).ids() and r["kept_in_training"] == 1


def test_training_refuses_a_stale_training_set(tmp_path):
    from opentrain.kernel.state import ensure
    from opentrain.recipes.service import RunService, ToolError

    state = ensure(tmp_path)
    HeldoutStore(state).add(_folder(tmp_path, "h1", "2026-11-01T00:00:00+00:00"), Controls(True, False))
    from opentrain.kernel.runspace import training_set

    srv = RunService(state, "trainer", None, trainfile.parse("trainer  fake"))
    data, manifest = training_set(state, srv.run.run_id)  # this chat's own training set
    data.parent.mkdir(parents=True, exist_ok=True)
    data.write_text('{"messages": []}\n')
    manifest.write_text(json.dumps({"tasks": [{"task_id": "h1"}]}))
    with pytest.raises(ToolError, match="stale"):
        srv.t_train_launch()


# ------------------------------------------------------------------ budget


def test_gpu_spend_cannot_pass_the_budget_and_api_spend_is_recorded(tmp_path):
    from opentrain.evals.sample import sample

    class Pricey:
        name = "pricey"

        def attempt(self, instruction, ws, *, task_id, timeout):
            return Attempt(task_id=task_id, model="pricey", passed=None, seconds=0.0, cost_usd=4.0)

    repo = tmp_path / "r"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    git(repo, "config", "user.email", "t@e.com")
    git(repo, "config", "user.name", "t")
    (repo / "a").write_text("x")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "base", when=T0)
    base = git(repo, "rev-parse", "HEAD")
    task = Task("t", "x", str(repo), base, base, "true")
    led = Ledger(tmp_path / "state", trainfile.Budget(10, 7, "$10 a week"))
    sample([task], Pricey(), 5, tmp_path / "state", led, workers=1)  # API calls: not capped by the GPU budget
    assert led.committed() == 0 and led.committed(kind="api") == 20.0
    led.reserve(6, "training")
    with pytest.raises(BudgetExceeded):
        led.reserve(6, "more training")  # GPU time past the cap is refused before it starts
    assert led.committed() == 6
    free = Ledger(tmp_path / "state2", trainfile.NO_BUDGET)
    free.reserve(1000, "training")  # no budget set: nothing is refused for money, and it is still recorded
    assert free.committed() == 1000


# ------------------------------------------------------------------ evaluator


def test_a_baseline_where_the_model_never_ran_is_not_kept(tmp_path):
    state = tmp_path / "s"
    repo = tmp_path / "r"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    git(repo, "config", "user.email", "t@e.com")
    git(repo, "config", "user.name", "t")
    (repo / "a").write_text("x")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "base", when=T0)
    base = git(repo, "rev-parse", "HEAD")
    t = Task("h", "x", str(repo), base, base, "false", created_at="2026-11-01T00:00:00+00:00")
    f = tmp_path / "b" / "h"
    f.mkdir(parents=True)
    (f / "task.toml").write_text(task_toml(t))
    (f / "instruction.md").write_text("x")
    HeldoutStore(state).add(f, Controls(True, False))

    class LoggedOut:
        name = "claude"

        def attempt(self, instruction, ws, *, task_id, timeout):
            return Attempt(task_id=task_id, model="claude", passed=None, seconds=0.1, error="not logged in")

    ev = Evaluator(state, 3)
    with pytest.raises(EvalBroken):
        ev.baseline(LoggedOut(), "frontier:claude")
    assert ev.scores_for("frontier:claude") is None


def test_a_model_that_runs_out_of_steps_scores_zero_instead_of_breaking_the_eval(tmp_path, capfd):
    """A small model that loops until the step limit failed the task; the endpoint was fine."""
    state = tmp_path / "s"
    repo = tmp_path / "r"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    git(repo, "config", "user.email", "t@e.com")
    git(repo, "config", "user.name", "t")
    (repo / "a").write_text("x")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "base", when=T0)
    base = git(repo, "rev-parse", "HEAD")
    t = Task("h", "x", str(repo), base, base, "false", created_at="2026-11-01T00:00:00+00:00")
    f = tmp_path / "b" / "h"
    f.mkdir(parents=True)
    (f / "task.toml").write_text(task_toml(t))
    (f / "instruction.md").write_text("x")
    HeldoutStore(state).add(f, Controls(True, False))

    class Loops:
        name = "base:tiny"

        def attempt(self, instruction, ws, *, task_id, timeout):
            return Attempt(task_id=task_id, model="tiny", passed=None, seconds=1.0,
                           error="stopped after 60 steps without finishing")

    scores = Evaluator(state, 3).baseline(Loops(), "base:tiny")
    assert [s.passed for s in scores] == [False]
    assert "h: stopped after 60 steps without finishing" in capfd.readouterr().err


# ------------------------------------------------------------------ verifier


def test_an_attempt_cannot_pass_by_rewriting_test_config(tmp_path, repo):
    base = git(repo, "rev-parse", "HEAD")
    (repo / "app.py").write_text("def f():\n    return 2\n")
    (repo / "tests" / "test_app.py").write_text("from app import f\n\ndef test_f():\n    assert f() == 2\n")
    git(repo, "commit", "-qam", "fix", when=T0 + timedelta(minutes=5))
    ref = git(repo, "rev-parse", "HEAD")
    t = Task("t", "x", str(repo), base, ref, f"{sys.executable} -m pytest -q -p no:cacheprovider", ("tests/test_app.py",))
    with workspace.checkout(t) as ws:
        (ws / "conftest.py").write_text(
            "import pytest\n\ndef pytest_collection_modifyitems(items):\n"
            "    for i in items:\n        i.add_marker(pytest.mark.skip)\n")
        (ws / "tests" / "test_other.py").write_text("def test_x():\n    assert True\n")
        v = workspace.run_tests(t, ws)
        assert not v.passed, v.output
        assert not (ws / "conftest.py").exists()


def test_an_attempt_cannot_delete_the_users_dependencies(tmp_path, repo, monkeypatch):
    monkeypatch.setattr(workspace, "ENV_CACHE", tmp_path / "cache")
    (repo / "node_modules" / "left-pad").mkdir(parents=True)
    (repo / "node_modules" / "left-pad" / "index.js").write_text("module.exports = 1\n")
    base = git(repo, "rev-parse", "HEAD")
    t = Task("t", "x", str(repo), base, base, "true")
    with workspace.checkout(t) as ws:
        assert (ws / "node_modules" / "left-pad" / "index.js").exists()
        import shutil

        shutil.rmtree(ws / "node_modules" / "left-pad")
    assert (repo / "node_modules" / "left-pad" / "index.js").exists()


def test_the_same_session_is_never_mined_twice(tmp_path):
    from opentrain.data import mine as mine_mod

    state = tmp_path / "s"
    HeldoutStore(state).add(_folder(tmp_path, "old-id", "2026-11-01T00:00:00+00:00", session="sess-1"),
                            Controls(True, False))

    class V:
        class session:
            session_id = "sess-1"

    monkey_id = "new-id"
    orig = mine_mod.task_id
    mine_mod.task_id = lambda v: monkey_id
    try:
        out = mine_mod.mine_one(V(), state)
    finally:
        mine_mod.task_id = orig
    assert out == {"outcome": "kept", "task_id": "old-id", "reason": "session already mined"}
    assert Store(state).ids() == []




def test_scoring_stops_after_the_first_attempts_all_fail_to_reach_the_model(tmp_path):
    """A wrong key fails every task the same way: stop after the first few and say what the endpoint said."""
    state = tmp_path / "s"
    repo = tmp_path / "r"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    git(repo, "config", "user.email", "t@e.com")
    git(repo, "config", "user.name", "t")
    (repo / "a").write_text("x")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "base", when=T0)
    base = git(repo, "rev-parse", "HEAD")
    for i in range(8):
        t = Task(f"h{i}", "x", str(repo), base, base, "false", created_at="2026-11-01T00:00:00+00:00")
        f = tmp_path / "b" / f"h{i}"
        f.mkdir(parents=True)
        (f / "task.toml").write_text(task_toml(t))
        (f / "instruction.md").write_text("x")
        HeldoutStore(state).add(f, Controls(True, False))
    calls = []

    class NoKey:
        name = "base:m"

        def attempt(self, instruction, ws, *, task_id, timeout):
            calls.append(task_id)
            return Attempt(task_id=task_id, model="m", passed=None, seconds=0.1,
                           error="model call failed: HTTP 401: X-Api-Key token is empty")

    ev = Evaluator(state, 3)
    ev.workers = 1
    with pytest.raises(EvalBroken, match="X-Api-Key token is empty"):
        ev.baseline(NoKey(), "base:m")
    assert len(calls) == 3


def test_scoring_the_base_without_the_trainers_key_says_so_before_any_attempt(tmp_path, monkeypatch):
    from opentrain.recipes.service import RunService, ToolError

    monkeypatch.delenv("TINKER_API_KEY", raising=False)
    tf = dataclasses.replace(trainfile.parse(trainfile.default_text()), trainer="tinker", base_model="Qwen/Qwen3.8-27B")
    state = tmp_path / ".opentrain"
    state.mkdir()
    srv = RunService(state, "t", None, tf)
    with pytest.raises(ToolError, match="no tinker key"):
        srv._base_runner()
