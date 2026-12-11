"""The held-out score's signal: partial credit on the tests that fail before the agent starts, ungraded tasks
out of every count, k attempts with pass@1 averaged, base scored beside a version, the behavior check decided
while every task runs (and against the training data), and no held-out task ids for the chat."""

from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

from opentrain.evals import harbor
from opentrain.evals.evaluator import (
    EvalBroken,
    Evaluator,
    LiveScores,
    Probe,
    combine,
    eval_attempts,
    headline,
    summarise,
)
from opentrain.evals.gate import Score, decide
from opentrain.kernel.plugs import Endpoint
from opentrain.kernel.record import RunRecord
from opentrain.recipes.data.behavior import compare, data_stats, fail_before, fail_before_credit

NOOP = ("FAILED tests/test_a.py::test_new - AttributeError: no attribute\n"
        "FAILED tests/test_a.py::test_other - assert 1 == 2\n"
        "===== 2 failed, 28 passed in 1.2s =====\n")


# ---------------------------------------------------------------- 1. partial credit on fail-before tests


def test_fail_before_names_the_failing_tests_and_how_many_ran():
    assert fail_before(NOOP) == {"tests": ["tests/test_a.py::test_new", "tests/test_a.py::test_other"], "ran": 30}
    # a test file that cannot be collected before the fix is one unit
    collect = "ERROR tests/test_new.py - ModuleNotFoundError: No module named 'pkg.new'\n=== 1 error in 0.1s ===\n"
    assert fail_before(collect) == {"tests": ["tests/test_new.py"], "ran": 1}
    assert fail_before("cargo test: 2 failures") is None  # not pytest: nothing named
    # the summary counts more failures than it names (-rN, or a plugin): cannot tell which
    assert fail_before("FAILED t.py::a\n=== 3 failed, 1 passed in 1s ===") is None


def test_credit_counts_only_the_tests_that_failed_before():
    rec = fail_before(NOOP)
    # doing nothing: 28 of 30 tests pass, but none of the target tests: 0, not 0.93
    assert fail_before_credit(NOOP, rec) == 0.0
    half = "FAILED tests/test_a.py::test_other - assert\n===== 1 failed, 29 passed in 1s =====\n"
    assert fail_before_credit(half, rec) == 0.5
    assert fail_before_credit("===== 30 passed in 1s =====", rec) == 1.0
    assert fail_before_credit("anything", rec, passed=True) == 1.0
    # target tests deleted: fewer tests run than before, so they did not pass
    assert fail_before_credit("===== 28 passed in 1s =====", rec) == 0.0
    # a file that no longer collects fails every unit in it
    broken = "ERROR tests/test_a.py - SyntaxError\n===== 1 error, 29 passed in 1s =====\n"
    assert fail_before_credit(broken, rec) == 0.0
    # no record: unknown, never the all-tests ratio
    assert fail_before_credit(half, None) is None
    assert fail_before_credit("no summary here", rec) is None


def test_a_file_level_unit_passes_only_when_nothing_in_it_fails():
    rec = {"tests": ["tests/test_new.py"], "ran": 1}
    assert fail_before_credit("===== 4 passed in 1s =====", rec) == 1.0
    assert fail_before_credit("FAILED tests/test_new.py::t1 - x\n=== 1 failed, 3 passed in 1s ===", rec) == 0.0


def test_credit_comes_from_the_tasks_own_fail_to_pass_tests_when_recorded():
    """Grading's per-test controls (fail_to_pass / pass_to_pass) are the truth; the do-nothing record is only the
    fallback for tasks certified before them."""
    import types

    from opentrain.recipes.data.behavior import f2p_credit, task_credit

    task = types.SimpleNamespace(fail_to_pass=("t.py::a", "t.py::b"), pass_to_pass=("t.py::c",))
    out = "PASSED t.py::a\nFAILED t.py::b - assert\nPASSED t.py::c\n===== 1 failed, 2 passed in 1s =====\n"
    assert task_credit(task, out, fail_before(NOOP)) == 0.5  # the record is not used: F2P is
    broke = "PASSED t.py::a\nPASSED t.py::b\nFAILED t.py::c - assert\n===== 1 failed, 2 passed in 1s =====\n"
    assert task_credit(task, broke, None) == 0.0  # a pass-to-pass test broke
    assert task_credit(task, "anything", None, passed=True) == 1.0
    assert f2p_credit({"t.py::a": "passed"}, ()) is None and f2p_credit(None, ("t.py::a",)) is None
    old = types.SimpleNamespace(fail_to_pass=())
    half = "FAILED tests/test_a.py::test_other - assert\n===== 1 failed, 29 passed in 1s =====\n"
    assert task_credit(old, half, fail_before(NOOP)) == 0.5 and task_credit(old, half, None) is None


def test_prove_records_what_the_do_nothing_run_fails(tmp_path, monkeypatch):
    def trial(name: str, reward: float, out: str) -> harbor.Trial:
        d = tmp_path / f"{name}-{reward}"
        (d / "verifier").mkdir(parents=True)
        (d / "verifier" / "test-stdout.txt").write_text(out)
        return harbor.Trial(name, reward, trial_dir=d)

    def fake_run(folders, *, agent, **kw):
        reward, out = (1.0, "=== 30 passed in 1s ===") if agent == "oracle" else (0.0, NOOP)
        return harbor.Run(trials=[trial(Path(f).name, reward, out) for f in folders])

    monkeypatch.setattr(harbor, "run", fake_run)
    proofs = harbor.prove([tmp_path / "t1"], work=tmp_path, sealed=True)
    assert proofs["t1"].ok and proofs["t1"].fail_before == fail_before(NOOP)


class FakeTask:
    def __init__(self, tid: str):
        self.task_id = tid

    def digest(self) -> str:
        return "d-" + self.task_id


class FakeStore:
    def __init__(self, root: Path, ids: list[str]):
        self.root, self._ids = root, ids
        root.mkdir(parents=True, exist_ok=True)

    def __iter__(self):
        return iter(FakeTask(i) for i in self._ids)

    def ids(self):
        return list(self._ids)

    def folder(self, tid):
        return self.root / tid


class Runner:
    name = "candidate"
    endpoint = Endpoint("http://localhost:9/v1", "m")


def _evaluator(tmp_path, ids, known, attempts=2):
    ev = Evaluator(tmp_path, cap=5, where="docker", attempts=attempts)
    ev.heldout = FakeStore(tmp_path / "heldout", ids)
    ev.check_tasks = lambda *a, **k: known
    return ev


def _trial(tmp_path, tid, reward, out, n=0):
    d = tmp_path / "trials" / f"{tid}__{n}"
    (d / "verifier").mkdir(parents=True)
    (d / "verifier" / "test-stdout.txt").write_text(out)
    return harbor.Trial(tid, reward, 10.0, trial_dir=d)


def test_container_scores_count_partial_credit_only_where_fail_before_is_known(tmp_path, monkeypatch):
    known = {"d-a": {"ok": True, "fail_before": fail_before(NOOP)}, "d-b": {"ok": True, "fail_before": None}}
    ev = _evaluator(tmp_path, ["a", "b"], known, attempts=1)
    half = "FAILED tests/test_a.py::test_other - assert\n===== 1 failed, 29 passed in 1s =====\n"
    monkeypatch.setattr(harbor, "model_context", lambda *a, **k: {})
    monkeypatch.setattr(harbor, "run", lambda folders, **kw: harbor.Run(trials=[
        _trial(tmp_path, "a", 0.0, half), _trial(tmp_path, "b", 0.0, half)]))
    by = {s.task_id: s for s in ev._score_all(Runner())}
    assert by["a"].partial_credit == 0.5  # one of the two tests that failed before passes now
    assert by["b"].partial_credit is None  # no record: not counted, not 29/30
    out = summarise(list(by.values()))
    assert out["partial_credit"] == 0.5 and out["partial_credit_tasks"] == 1


# ---------------------------------------------------------------- 2. ungraded out of every count


def test_ungraded_tasks_are_out_of_the_pass_rate_and_out_of_n():
    scores = ([Score(f"p{i}", True) for i in range(2)] + [Score(f"f{i}", False) for i in range(21)]
              + [Score(f"u{i}", False, graded=False, end_reason="model_error") for i in range(6)])
    out = summarise(scores)
    assert (out["passed"], out["tasks"], out["ungraded"]) == (2, 23, 6) and out["pass_rate"] == round(2 / 23, 4)
    assert "2/23" in headline("base", out) and "6 ungraded" in headline("base", out)


def test_the_web_pages_count_graded_tasks_only():
    from opentrain.web.api import _count, normalize_scores, score_summary

    rows = ([{"task_id": f"p{i}", "passed": True, "graded": True} for i in range(2)]
            + [{"task_id": f"f{i}", "passed": False, "graded": True} for i in range(21)]
            + [{"task_id": f"u{i}", "passed": False, "graded": False} for i in range(6)])
    got = normalize_scores({"scores": rows})
    assert got["u0"]["passed"] is None  # an ungraded task is no verdict, not a fail
    summ = score_summary(got)
    assert (summ["passed"], summ["tasks"], summ["ungraded"]) == (2, 23, 6)
    assert _count({t: r["passed"] for t, r in got.items()}) == {"passed": 2, "tasks": 23}


# ---------------------------------------------------------------- 3. k attempts


def test_attempts_default_to_one_and_are_configurable(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENTRAIN_EVAL_ATTEMPTS", raising=False)
    assert eval_attempts("docker") == 1 and eval_attempts("local") == 1
    monkeypatch.setenv("OPENTRAIN_EVAL_ATTEMPTS", "3")
    assert eval_attempts("docker") == 3 and Evaluator(tmp_path, 1, where="docker").attempts == 3


def test_attempts_combine_into_pass_at_1_and_pass_at_k():
    s = combine("t", [Score("t", True, 10.0, 100, tool_calls=4, edited=True, partial_credit=1.0),
                      Score("t", False, 30.0, 300, tool_calls=8, edited=False, partial_credit=0.5)])
    assert s.passed and s.pass_frac == 0.5 and s.attempts == 2 and s.seconds == 10.0  # seconds of the pass
    assert s.tokens == 200 and s.tool_calls == 6 and s.partial_credit == 0.75
    flaky = combine("u", [Score("u", False, graded=False), Score("u", True)])
    assert flaky.graded and flaky.pass_frac == 1.0  # the ungraded attempt counts for nothing
    out = summarise([s, combine("v", [Score("v", False), Score("v", False)])])
    assert out["pass_rate"] == 0.25 and out["pass_at_k"] == 0.5 and out["passed"] == 1
    assert out["attempts_per_task"] == 2 and out["attempts_run"] == 4
    assert "pass@1 25%" in headline("v1", out) and "4 attempts run" in headline("v1", out)


def test_harbor_gets_k_attempts_and_trials_group_by_task(tmp_path, monkeypatch):
    known = {"d-a": {"ok": True}, "d-b": {"ok": True}}
    ev = _evaluator(tmp_path, ["a", "b"], known, attempts=2)
    seen = {}

    def fake_run(folders, *, attempts, **kw):
        seen["attempts"] = attempts
        return harbor.Run(trials=[_trial(tmp_path, "a", 1.0, "", 0), _trial(tmp_path, "a", 0.0, "", 1),
                                  _trial(tmp_path, "b", 0.0, "", 0), _trial(tmp_path, "b", 0.0, "", 1)])

    monkeypatch.setattr(harbor, "model_context", lambda *a, **k: {})
    monkeypatch.setattr(harbor, "run", fake_run)
    by = {s.task_id: s for s in ev._score_all(Runner())}
    assert seen["attempts"] == 2
    assert (by["a"].passed, by["a"].pass_frac, by["a"].attempts) == (True, 0.5, 2)
    assert (by["b"].passed, by["b"].pass_frac) == (False, 0.0)


def test_the_gate_compares_mean_pass_at_1_so_one_unlucky_attempt_is_not_a_regression():
    base = [Score(f"t{i}", i < 4) for i in range(10)]  # 40%, one attempt
    cand = [Score(f"t{i}", True, pass_frac=0.5, attempts=2) if i < 4 else
            Score(f"t{i}", i < 8, pass_frac=1.0 if i < 8 else 0.0, attempts=2) for i in range(10)]
    d = decide(base, cand, "quality", min_gain=0.05)
    assert d.regressions == [] and d.summary["pass_rate"] == 0.6 and d.summary["current_pass_rate"] == 0.4
    assert len(d.fixed) == 4


# ---------------------------------------------------------------- 5. the behavior check while every task runs


def test_a_flagged_behavior_check_stops_the_attempts_still_running(tmp_path, monkeypatch):
    from opentrain.kernel import progress

    ids = [str(i) for i in range(8)]
    ev = _evaluator(tmp_path, ids, {f"d-{i}": {"ok": True} for i in ids}, attempts=2)
    calls = []

    def fake_run(folders, *, work, attempts, **kw):
        calls.append(([Path(f).name for f in folders], attempts))
        for name in sorted(Path(f).name for f in folders)[:5]:  # Harbor runs tasks in order: the probe's first
            d = work / "ot-x" / "trials" / f"{name}__0"
            d.mkdir(parents=True)
            (d / "result.json").write_text(json.dumps({"task_name": name,
                                                       "verifier_result": {"rewards": {"reward": 0.0}}}))
        end = time.time() + 20
        while time.time() < end:  # the rest keep running until stopped
            if progress.cancelled():
                raise progress.Cancelled()
            time.sleep(0.05)
        raise AssertionError("the behavior check did not stop the run")

    monkeypatch.setattr(harbor, "model_context", lambda *a, **k: {})
    monkeypatch.setattr(harbor, "run", fake_run)
    ev._trial_score = lambda task, tr, known: Score(task.task_id, False, 5.0, tool_calls=1, edited=False)
    run = RunRecord(tmp_path).open("test", {})
    baseline = [Score(i, False, 100, tool_calls=40, edited=True) for i in ids]
    with pytest.raises(EvalBroken, match="stopped before full evaluation"):
        ev.request(Runner(), "v1", run, behavior_baseline=baseline)
    assert len(calls) == 1 and sorted(calls[0][0]) == ids and calls[0][1] == 2  # every task started at once
    assert set(run.last("behavior_probe")["data"]["collapsed"]) >= {"median_tool_calls", "edit_share"}
    # a stopped eval is its own kind, never read as the version's score, and saves no score file
    assert run.last("eval") is None
    ev_event = run.last("eval_stopped")["data"]
    assert ev_event["stopped_after_probe"] and len(ev_event["scores"]) == 5
    assert ev.scores_for("v1") is None and ev.requests_used(run) == 1


def test_the_check_waits_for_a_base_still_being_scored():
    base = LiveScores()
    probe = Probe(base)
    ids = probe.begin([str(i) for i in range(8)])
    assert ids == ["0", "1", "2", "3", "4"]
    for i in ids:
        probe.seen(Score(i, False, 5.0, tool_calls=1, edited=False))
    assert probe.decide() is None  # the base's attempts on these tasks are still running
    for i in ids:
        base.seen(Score(i, False, 100.0, tool_calls=40, edited=True))
    verdict = probe.decide()
    assert verdict is not None and not verdict["continue"] and verdict["shared_tasks"] == 5


def test_a_base_that_failed_leaves_the_check_inconclusive_not_stuck():
    base = LiveScores()
    probe = Probe(base)
    probe.begin(["a"])
    probe.seen(Score("a", False, tool_calls=1, edited=False))
    base.failed("could not serve the base")
    v = probe.decide()
    assert v["continue"] and "could not serve" in v["inconclusive"]


def test_turning_the_check_off_is_recorded(tmp_path, monkeypatch):
    ev = _evaluator(tmp_path, ["a"], {"d-a": {"ok": True}}, attempts=1)
    monkeypatch.setattr(ev, "_score_all", lambda runner, ids=None, probe=None: [Score("a", True)] if probe is None
                        else pytest.fail("the check ran"))
    run = RunRecord(tmp_path).open("test", {})
    monkeypatch.setenv("OPENTRAIN_EVAL_BEHAVIOR_CHECK", "0")
    ev.request(Runner(), "v1", run, behavior_baseline=[Score("a", False, tool_calls=3)])
    assert run.last("behavior_probe_skipped") and run.last("behavior_probe") is None


# ---------------------------------------------------------------- 6. the check against the training data


def _rows(tool_calls, edited):
    return [Score(str(i), False, 50.0, tool_calls=tool_calls, edited=e) for i, e in enumerate(edited)]


def test_behaving_like_the_training_data_is_not_a_collapse():
    base = _rows(47, [True] * 4)
    cand = _rows(12, [True, False, False, False])  # 25% edit, 12 calls
    alone = compare(base, cand)
    assert set(alone["collapsed"]) == {"median_tool_calls", "edit_share"}
    like_data = compare(base, cand, {"median_tool_calls": 14, "edit_share": 0.3, "episodes": 40})
    assert like_data["collapsed"] == [] and like_data["continue"]
    assert "trained on episodes with a median of 14 tool calls, 30% editing" in like_data["trained_vs_did"]
    unlike = compare(base, cand, {"median_tool_calls": 40, "edit_share": 0.9})
    assert set(unlike["collapsed"]) == {"median_tool_calls", "edit_share"}  # far from both: flagged


def test_data_stats_from_a_training_set(tmp_path):
    def call(name):
        return {"type": "function", "function": {"name": name, "arguments": "{}"}}

    rows = [{"messages": [{"role": "user", "content": "x"},
                          {"role": "assistant", "content": "", "tool_calls": [call("read"), call("edit")]}]},
            {"messages": [{"role": "assistant", "content": "", "tool_calls": [call("bash")] * 4}]},
            {"messages": [{"role": "assistant", "content": "no tools"}]}]
    p = tmp_path / "train.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    st = data_stats(p)
    assert st == {"episodes": 2, "median_tool_calls": 3.0, "edit_share": 0.5, "edit_call_share": round(1 / 6, 4)}
    assert data_stats(tmp_path / "missing.jsonl") is None


# ---------------------------------------------------------------- 4. base scored beside the version


def test_a_version_without_a_base_score_gets_base_scored_at_the_same_time(tmp_path, monkeypatch):
    from opentrain.evals.registry import Registry
    from opentrain.kernel.trainfile import Trainfile
    from opentrain.recipes import service

    state = tmp_path / ".opentrain"
    state.mkdir()
    srv = service.RunService(state, "evaluator", None, Trainfile())
    ids = ["a", "b"]
    base_scores = [Score(i, i == "a", 10.0, tool_calls=9, edited=True) for i in ids]
    cand_scores = [Score(i, True, 5.0, tool_calls=8, edited=True) for i in ids]
    seen, saved = {}, {}

    def fake_request(self, runner, name, run, *, behavior_baseline=None, behavior_check=None, data_stats=None):
        seen.setdefault("share", {})[name] = self.share
        if name.startswith("base:"):
            time.sleep(0.2)
            for s in base_scores:
                self.live.seen(s)
            self.live.done(base_scores)
            return base_scores
        assert isinstance(behavior_baseline, LiveScores)  # no "score base first" refusal
        end = time.time() + 5
        while behavior_baseline.on(ids) is None and time.time() < end:
            time.sleep(0.05)
        seen["base_landed"] = behavior_baseline.on(ids) is not None
        self.last_probe = {"shared_tasks": 2, "collapsed": [], "continue": True}
        return cand_scores

    @contextmanager
    def serving(self, runner, what):
        yield [0.0]

    monkeypatch.setattr(Evaluator, "request", fake_request)
    monkeypatch.setattr(Evaluator, "check_tasks", lambda self, *a, **k: {})
    monkeypatch.setattr(Evaluator, "save_scores", lambda self, name, scores: saved.__setitem__(name, scores))
    monkeypatch.setattr(Evaluator, "scores_for", lambda self, name: saved.get(name))
    monkeypatch.setattr(Registry, "get", lambda self, v: type("V", (), {"is_prompt": False, "run_id": None})())
    monkeypatch.setattr(service.RunService, "_serving", serving)
    monkeypatch.setattr(service.RunService, "_runner_for", lambda self, v: type("R", (), {"name": "v1"})())
    monkeypatch.setattr(service.RunService, "_base_runner", lambda self: type("R", (), {"name": "base"})())
    out = srv.t_eval_request("v1")
    base_name = f"base:{srv.tf.base_model}"
    assert seen["base_landed"] and saved[base_name] == base_scores and saved["v1"] == cand_scores
    assert set(seen["share"].values()) == {2}  # the two split the containers
    assert out["base_scored_beside"]["passed"] == 1 and out["base_scored_beside"]["tasks"] == 2


# ---------------------------------------------------------------- 7. no held-out task ids for the chat


def test_the_chat_never_sees_which_held_out_tasks_failed():
    from opentrain.kernel.tools.train import _sealed_result
    from opentrain.recipes.service import _sealed_event

    job = {"kind": "eval", "result": {"passed": 2, "tasks": 23, "per_task": [{"task_id": "secret-1", "passed": False}]}}
    shown = _sealed_result(job)
    assert shown["passed"] == 2 and "secret-1" not in json.dumps(shown)
    assert _sealed_result({"kind": "sample", "result": {"x": 1}}) == {"x": 1}
    ev = {"kind": "eval", "data": {"passed": 2, "scores": [{"task_id": "secret-1", "passed": False}]}}
    assert "secret-1" not in json.dumps(_sealed_event(ev)) and _sealed_event(ev)["data"]["passed"] == 2
    line = headline("v1", summarise([Score("secret-1", False), Score("secret-2", True)]))
    assert "secret" not in line and "1/2" in line


def test_live_scores_are_safe_across_threads():
    live = LiveScores()
    threads = [threading.Thread(target=live.seen, args=(Score(str(i), True),)) for i in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert live.on([str(i) for i in range(20)]) is not None


def test_a_mostly_ungraded_probe_is_inconclusive_not_a_stop():
    from opentrain.evals.evaluator import LiveScores, Probe

    ids = [f"t{i}" for i in range(5)]
    base = LiveScores([Score(i, False, 100, tool_calls=40, edited=True) for i in ids])
    p = Probe(base, None)
    p.ids = ids
    p.got = {i: Score(i, False, graded=i == "t0") for i in ids}
    out = p.decide()
    assert out is None or out["continue"] is True
