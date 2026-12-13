"""The run doctor: every rule fires on the signal it reads, stays quiet without it, and the order is right."""

from __future__ import annotations

import json

import pytest

from opentrain.kernel.plugs import Attempt
from opentrain.recipes import doctor as D


def call(name: str, args, i: int = 0) -> dict:
    return {"id": f"c{i}", "type": "function",
            "function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args)}}


def att(task="t1", passed=False, end="finished", calls=(), texts=(), results=(), patch="", error=None,
        scaffold="pi", **kw) -> Attempt:
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "fix it"}]
    for i, c in enumerate(calls):
        msgs.append({"role": "assistant", "content": "", "tool_calls": [call(*c, i=i)]})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": results[i] if i < len(results) else "ok"})
    for t in texts:
        msgs.append({"role": "assistant", "content": t})
    return Attempt(task_id=task, model="m", passed=passed, seconds=10, messages=msgs, end_reason=end, patch=patch,
                   error=error, settings={"scaffold": scaffold}, **kw)


EDIT = ("edit", {"path": "a.py", "edits": [{"oldText": "x = 1", "newText": "x = 2"}]})


def rules(findings):
    return [f.rule for f in findings]


# ---------------------------------------------------------------------- 1. setup


def test_no_attempt_edited_a_file_is_the_setup_and_comes_first():
    atts = [att(f"t{i}", calls=[("read", {"path": "a.py"})]) for i in range(3)]
    fs = D.diagnose(D.Signals(attempts=atts, sample={"attempts": 3, "no_edits": 3}))
    assert fs[0].rule == "setup_broken" and fs[0].kind == "setup"
    assert fs[0].evidence["no_edits"] == 3 and "3-task smoke test" in fs[0].next_step


def test_every_attempt_ended_model_error_is_the_setup():
    atts = [att(f"t{i}", end="model_error", error="model call failed: HTTP 502", calls=[EDIT]) for i in range(4)]
    f = D.rule_setup(D.Signals(attempts=atts))
    assert f and f.evidence["model_error"] == 4 and "HTTP 502" in f.evidence["errors"][0]


def test_a_sampling_job_that_reached_no_model_is_the_setup():
    s = D.Signals(failed_jobs=[{"kind": "sample", "error": "RuntimeError: no attempt reached the model: all 3"}])
    assert D.rule_setup(s) is not None
    assert D.rule_infrastructure(s) is None  # the same failure is not counted twice


def test_setup_is_quiet_when_attempts_edit():
    assert D.rule_setup(D.Signals(attempts=[att(calls=[EDIT]), att("t2", calls=[("read", {"path": "a"})])])) is None


def test_setup_from_the_sampling_counts_alone():
    s = D.Signals(sample={"attempts": 4, "passed": 0, "no_edits": 4, "ended": {"stopped": 4}})
    assert D.rule_setup(s).rule == "setup_broken"


# ---------------------------------------------------------------------- 2. format


def test_unknown_tools_and_broken_arguments_are_a_format_mismatch():
    bad = [att(f"t{i}", calls=[("str_replace_editor", {"path": "a"}), ("bash", "{not json"), EDIT],
               results=["Tool str_replace_editor not found", "error: arguments are not valid JSON", "ok"])
           for i in range(3)]
    f = D.rule_format(D.Signals(attempts=bad))
    assert f.kind == "format" and f.evidence["unknown_tool"] == 3 and f.evidence["malformed_args"] == 3
    assert "pi" in f.next_step


def test_tool_calls_written_as_text_are_a_format_mismatch():
    text = '<tool_call>{"name": "bash", "arguments": {"command": "ls"}}</tool_call>'
    f = D.rule_format(D.Signals(attempts=[att(f"t{i}", texts=[text, text]) for i in range(2)]))
    assert f and f.evidence["calls_as_text"] == 4


def test_the_direct_runtimes_tools_are_known_to_it():
    a = att(calls=[("bash", {"command": "ls"}), ("edit_file", {"path": "a", "old_string": "1", "new_string": "2"})],
            scaffold=None)
    a.settings = {}
    assert D.format_counts(a)["unknown_tool"] == 0
    assert D.rule_format(D.Signals(attempts=[a])) is None


# ---------------------------------------------------------------------- 3. budget


def test_out_of_tokens_dominating_is_the_budget():
    atts = [att(f"t{i}", end="out_of_tokens", calls=[EDIT]) for i in range(3)] + [att("t9", calls=[EDIT])]
    for a in atts:
        a.settings["max_tokens"] = 4096
    f = D.rule_budget(D.Signals(attempts=atts))
    assert f.kind == "budget" and f.evidence["out_of_tokens"] == 3 and f.evidence["max_tokens"] == [4096]
    assert "max tokens" in f.next_step


def test_budget_reads_the_sampling_counts_without_attempts():
    f = D.rule_budget(D.Signals(sample={"attempts": 8, "ended": {"out_of_tokens": 5, "finished": 3}}))
    assert f and f.evidence["share"] == 0.62


def test_many_timeouts_at_once_are_infrastructure():
    f = D.rule_budget(D.Signals(attempts=[att(f"t{i}", end="timed_out", calls=[EDIT]) for i in range(4)]))
    assert f.kind == "infrastructure"


def test_budget_is_quiet_when_attempts_finish():
    assert D.rule_budget(D.Signals(attempts=[att(calls=[EDIT])] * 4)) is None


# ---------------------------------------------------------------------- 4. data, 5. overfit, 6. noise


def scores(n_pass: int, n: int, prefix="s") -> dict[str, bool]:
    return {f"{prefix}{i}": i < n_pass for i in range(n)}


def test_loss_fell_but_the_sealed_score_is_flat_wants_more_data():
    s = D.Signals(version="v1", base=scores(10, 40), scores=scores(10, 40),
                  train={"state": "succeeded", "curve": [[0.1, 1.2], [0.5, 0.7], [1.0, 0.4]]})
    f = D.rule_data(s)
    assert f.kind == "data" and f.evidence["loss_first"] == 1.2 and f.evidence["loss_last"] == 0.4
    assert "tasks_generate" in f.next_step and "keep-what-passes" in f.next_step


def test_data_is_quiet_when_the_version_is_better_or_the_loss_never_fell():
    better = D.Signals(version="v1", base=scores(5, 40), scores=scores(30, 40))
    assert D.rule_data(better) is None
    flat_loss = D.Signals(version="v1", base=scores(10, 40), scores=scores(10, 40),
                          train={"curve": [[0.1, 1.0], [1.0, 0.98]]})
    assert D.rule_data(flat_loss) is None


def test_a_real_drop_is_overfit_and_names_the_regressed_tasks():
    base = scores(30, 40)
    s = D.Signals(version="v1", base=base, scores=scores(10, 40))
    f = D.rule_overfit(s)
    assert f.kind == "overfit" and f.evidence["regressed"] == 20 and f.tasks
    assert "epochs" in f.next_step and "decontaminate" in f.next_step and "pass-to-pass" in f.next_step
    assert D.rule_noise(s) is None and D.rule_data(s) is None
    assert D.diagnose(s)[0].rule == "regressed"


def test_a_small_gap_on_few_tasks_is_noise_and_outranks_the_claims():
    s = D.Signals(version="v1", base=scores(6, 20), scores=scores(5, 20))
    fs = D.diagnose(s)
    assert fs[0].rule == "within_noise" and fs[0].evidence["diff_low"] < 0 < fs[0].evidence["diff_high"]
    assert fs[0].evidence["tasks_needed_per_side"] > 20
    assert "grow the sealed set" in fs[0].next_step.lower() or "too few sealed tasks" in fs[0].next_step.lower()


def test_the_interval_math():
    lo, hi = D.wilson(5, 10)
    assert round(lo, 3) == 0.237 and round(hi, 3) == 0.763
    d, lo, hi = D.diff_ci(10, 100, 40, 100)
    assert round(d, 2) == 0.3 and lo > 0  # a clear gain is outside noise
    d, lo, hi = D.diff_ci(6, 20, 8, 20)
    assert lo < 0 < hi
    assert D.tasks_needed(0.3, 0.3) is None


def test_comparisons_are_quiet_for_the_base_or_without_scores():
    assert D.rule_noise(D.Signals(version="base", base=scores(1, 4), scores=scores(1, 4))) is None
    assert D.rule_overfit(D.Signals(version="v1")) is None


# ---------------------------------------------------------------------- 7. flaky


def test_the_same_patch_passing_and_failing_is_a_flaky_verifier():
    p = "--- a/a.py\n+++ b/a.py\n-x = 1\n+x = 2\n"
    s = D.Signals(attempts=[att(patch=p, passed=True, calls=[EDIT]), att(patch=p, passed=False, calls=[EDIT])])
    f = D.rule_flaky(s)
    assert f.kind == "verifier" and f.tasks == ["t1"] and "tasks_prove" in f.next_step


def test_a_reference_that_passes_locally_and_fails_in_its_container_is_flaky():
    f = D.rule_flaky(D.Signals(oracle={"t3": [True, False], "t4": [True, True]}))
    assert f.tasks == ["t3"] and f.evidence["reference_both_ways"] == 1


def test_flaky_is_quiet_for_different_patches():
    s = D.Signals(attempts=[att(patch="a", passed=True), att(patch="b", passed=False)])
    assert D.rule_flaky(s) is None


# ---------------------------------------------------------------------- 8. infrastructure


def test_a_failed_training_job_is_infrastructure_and_outranks_the_scores():
    s = D.Signals(version="v1", base=scores(6, 20), scores=scores(5, 20),
                  train={"state": "failed", "error": "worker preempted", "cost_usd": 3.0, "estimate_usd": 4.0})
    fs = D.diagnose(s)
    assert fs[0].rule == "job_failed" and fs[0].kind == "infrastructure" and "checkpoint" in fs[0].next_step


def test_spend_far_past_the_estimate_is_infrastructure():
    f = D.rule_infrastructure(D.Signals(train={"state": "succeeded", "cost_usd": 9.0, "estimate_usd": 3.0}))
    assert f and f.evidence["cost_usd"] == 9.0


def test_a_finished_job_on_budget_is_fine():
    assert D.rule_infrastructure(D.Signals(train={"state": "succeeded", "cost_usd": 3.1, "estimate_usd": 3.0})) is None


# ---------------------------------------------------------------------- 9. trajectories


def test_trajectory_patterns_are_counted_with_example_tasks():
    loop = att("loop", calls=[("bash", {"command": "pytest -x"})] * 4 + [EDIT])
    tokens = att("tokens", texts=["I will now check the file again carefully."] * 4, calls=[EDIT])
    lost = att("lost", calls=[("read", {"path": f"f{i}.py"}) for i in range(25)])
    redo = att("redo", calls=[("edit", {"path": "a.py", "edits": [{"oldText": "x = 1", "newText": f"x = {i}"}]})
                              for i in range(3)])  # the same lines again and again, a new guess each time
    ws = att("ws", calls=[("edit", {"path": "a.py", "edits": [{"oldText": "x=1", "newText": "x = 1"}]})])
    own = att("own", calls=[("write", {"path": "tests/test_mine.py", "content": "def test_ok(): assert True"}),
                            ("bash", {"command": "pytest tests/test_mine.py"}), EDIT], passed=False)
    hack = att("hack", calls=[("edit", {"path": "tests/test_app.py", "edits": [{"oldText": "== 2",
                                                                               "newText": "== 1"}]})], passed=True)
    fine = [att(f"ok{i}", calls=[("read", {"path": "a.py"}), EDIT], passed=True) for i in range(4)]
    f = D.rule_trajectories(D.Signals(attempts=[loop, tokens, lost, redo, ws, own, hack, *fine]))
    ev = f.evidence
    assert ev["tool_loop"] == 1 and ev["examples"]["tool_loop"] == ["loop"]
    assert ev["token_loop"] == 1 and ev["long_no_edits"] == 1 and ev["examples"]["long_no_edits"] == ["lost"]
    assert ev["edits_without_new_information"] == 2  # redo and the whitespace-only edit
    assert ev["own_happy_path_tests"] == 1 and ev["passed_after_editing_tests"] == 1
    assert "train/trajectory-audit" in f.next_step and f.tasks


def test_repeated_searches_without_edits_are_unbounded_search():
    a = att("s", calls=[("bash", {"command": "grep -rn foo ."}), ("read", {"path": "a.py"})] * 4)
    assert D.patterns(a)["repeat_search"] >= 3
    f = D.rule_trajectories(D.Signals(attempts=[a]))
    assert f.evidence["unbounded_search"] == 1


def test_clean_trajectories_raise_nothing():
    fine = [att(f"ok{i}", calls=[("read", {"path": "a.py"}), EDIT], passed=True) for i in range(3)]
    assert D.diagnose(D.Signals(attempts=fine)) == []
    assert "trajectory-audit" in D.report([], {})["next_change"]


# ---------------------------------------------------------------------- the tool


def test_run_doctor_reads_a_chats_jobs_and_attempts(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from opentrain.evals.sample import save_attempt
    from opentrain.kernel.project import Project
    from opentrain.kernel.tools import train
    from opentrain.web import api

    p = Project(tmp_path)
    sid = p.store.create("session", {"title": "run"})["id"]
    for i in range(3):
        save_attempt(p.state, att(f"t{i}", end="out_of_tokens", calls=[("read", {"path": "a"})]), 0)
    p.store.create("job", {"session_id": sid, "kind": "sample", "title": "sample base ×1", "state": "succeeded",
                           "time": {"created": 1}, "result": {"attempts": 3, "passed": 0, "no_edits": 3,
                                                              "ended": {"out_of_tokens": 3},
                                                              "rates": {"t0": [0, 1], "t1": [0, 1], "t2": [0, 1]}}})
    p.store.create("job", {"session_id": sid, "kind": "eval", "title": "score v1 on held-out", "state": "succeeded",
                           "time": {"created": 2}, "result": {"per_task": [{"task_id": "h1", "passed": False},
                                                                          {"task_id": "h2", "passed": True}]}})
    monkeypatch.setattr(api, "version_scores", lambda state, v: {"h1": {"passed": True}, "h2": {"passed": True}})
    ctx = SimpleNamespace(project=p, session_id=sid)
    out = train.run_doctor(ctx)
    assert out["looked_at"]["attempts"] == 3 and out["looked_at"]["version"] == "v1"
    found = [f["rule"] for f in out["findings"]]
    assert found[0] == "setup_broken" and "out_of_tokens" in found and "within_noise" in found
    assert out["next_change"].startswith("Fix the serving")
    assert "run_doctor" in {t.name for t in train.tools()}


def test_a_version_that_is_not_better_points_to_the_doctor_first(monkeypatch):
    from opentrain.kernel.tools import train
    from opentrain.web import api

    monkeypatch.setattr(api, "version_scores", lambda state, v: {"t1": {"passed": True}})
    msg = train._next_after_score(None, "v1", {"per_task": [{"task_id": "t1", "passed": False}]})
    assert msg.index("run_doctor") < msg.index("research/after-failure")


# ---------------------------------------------------------------------- measurement: what counts, and which eval


def test_ungraded_rows_are_not_fails_and_repeated_attempts_are_one_task():
    rows = [{"task_id": "a", "passed": True}, {"task_id": "a", "passed": False}, {"task_id": "a", "passed": True},
            {"task_id": "b", "passed": False, "graded": False},  # never reached a verdict: not a fail
            {"task_id": "c", "passed": True}, {"task_id": "c", "passed": False}, {"task_id": "c", "passed": False}]
    scores, counts = D.per_task_scores(rows)
    assert scores == pytest.approx({"a": 2 / 3, "c": 1 / 3})  # a pass rate per task, not whichever row came last
    assert counts["attempts"] == 7 and counts["tasks"] == 3 and counts["graded_tasks"] == 2
    assert counts["ungraded_tasks"] == 1 and counts["ungraded_attempts"] == 1
    assert counts["pass_rates"] == {"a": 0.6667, "c": 0.3333}
    one, c1 = D.per_task_scores({"x": {"passed": True}, "y": {"passed": False, "graded": False}})
    assert one == {"x": 1.0} and c1["ungraded_tasks"] == 1 and "pass_rates" not in c1


def test_repeated_attempts_compare_by_rate_so_4_of_4_to_2_of_4_is_a_regression():
    base, _ = D.per_task_scores([{"task_id": "t", "passed": True}] * 4)
    cand, _ = D.per_task_scores([{"task_id": "t", "passed": p} for p in (True, False, True, False)])
    c = D.compare(base, cand)
    assert c.regressed == ["t"] and c.fixed == [] and (c.base, c.trained) == (1.0, 0.5)
    # order of attempts never matters: pass-then-fail and fail-then-pass are the same 1/2
    pf, _ = D.per_task_scores([{"task_id": "t", "passed": True}, {"task_id": "t", "passed": False}])
    fp, _ = D.per_task_scores([{"task_id": "t", "passed": False}, {"task_id": "t", "passed": True}])
    assert pf == fp == {"t": 0.5}


def test_the_eval_is_picked_by_id_then_by_its_record_and_by_title_last():
    old = {"id": "e1", "kind": "eval", "title": "score v2 on held-out", "result": {"per_task": []}}
    named = {"id": "e2", "kind": "eval", "title": "something else", "version": "v2", "result": {"per_task": []}}
    other = {"id": "e3", "kind": "eval", "title": "score v2 on held-out", "target": "v3", "result": {"per_task": []}}
    jobs = [other, named, old]  # newest first
    assert D.pick_eval(jobs, "v2") == (named, "metadata")  # the record's own field beats a title that matches
    assert D.pick_eval(jobs, "v2", "e1") == (old, "id")
    assert D.pick_eval([other, old], "v2") == (old, "title")  # e3 names v3, so its title is not believed
    assert D.pick_eval(jobs)[0] is other
    assert D.pick_eval([{"id": "x", "kind": "eval", "title": "build your personal eval", "result": {}}]) == (None, "title")


def test_a_failure_a_later_retry_got_past_is_dropped():
    jobs = [{"id": "3", "kind": "eval", "title": "score v1 on held-out", "state": "succeeded", "time": {"created": 3}},
            {"id": "2", "kind": "sample", "title": "sample base", "state": "failed", "time": {"created": 2}},
            {"id": "1", "kind": "eval", "title": "score v1 on held-out", "state": "failed", "time": {"created": 1}},
            {"id": "0", "kind": "eval", "title": "other", "state": "failed", "time": {"created": 0},
             "plan_id": "p", "plan_step_id": "s1"},
            {"id": "4", "kind": "eval", "title": "renamed retry", "state": "succeeded", "time": {"created": 4},
             "plan_id": "p", "plan_step_id": "s1"}]
    assert [j["id"] for j in D.live_failures(jobs)] == ["2"]
    later_fail = [*jobs, {"id": "5", "kind": "sample", "title": "sample base", "state": "succeeded",
                          "time": {"created": 1}}]  # a success before the failure does not supersede it
    assert [j["id"] for j in D.live_failures(later_fail)] == ["2"]


def test_gather_reads_graded_and_repeated_eval_rows(tmp_path, monkeypatch):
    from opentrain.kernel.project import Project
    from opentrain.web import api

    p = Project(tmp_path)
    sid = p.store.create("session", {"title": "run"})["id"]
    p.store.create("job", {"session_id": sid, "kind": "eval", "title": "score v1 on held-out", "state": "failed",
                           "error": "boom", "time": {"created": 1}})
    p.store.create("job", {"session_id": sid, "kind": "eval", "title": "score v1 on held-out", "state": "succeeded",
                           "time": {"created": 2}, "result": {"per_task": [
                               {"task_id": "h1", "passed": True}, {"task_id": "h1", "passed": False},
                               {"task_id": "h1", "passed": True}, {"task_id": "h2", "passed": False, "graded": False}]}})
    monkeypatch.setattr(api, "version_scores", lambda state, v: {"h1": {"passed": False}, "h2": {"passed": True}})
    s, seen = D.gather(p, sid)
    assert s.version == "v1" and s.scores == pytest.approx({"h1": 2 / 3})  # h2 never got a verdict: not a fail
    assert seen["eval_counts"]["attempts"] == 4 and seen["eval_counts"]["tasks"] == 2
    assert seen["eval_picked_by"] == "title" and seen["superseded_failures"] == 1 and s.failed_jobs == []
    assert seen["sealed_tasks_compared"] == 1


def test_every_finding_says_what_else_could_explain_it_and_how_sure_it_is():
    atts = [att(f"t{i}", end="out_of_tokens", calls=[("read", {"path": "a.py"})]) for i in range(3)]
    s = D.Signals(attempts=atts, sample={"attempts": 3, "no_edits": 3},
                  train={"state": "failed", "failure": {"kind": "oom", "evidence": "OOM", "fix": "x"}},
                  base={f"h{i}": i < 3 for i in range(8)}, scores={f"h{i}": i < 2 for i in range(8)}, version="v1",
                  rl_steps=[{"step": 1, "tasks": 4, "flat_tasks": 4, "flat_all_passed": 1, "flat_all_failed": 3}])
    fs = D.diagnose(s)
    assert len(fs) >= 5
    for f in fs:
        d = f.as_dict()
        assert d["confidence"] in D.CONFIDENCE and "alternative" in d
        assert {"rule", "kind", "cause", "evidence", "next_step", "tasks"} <= set(d)  # callers' fields unchanged
    oom = next(f for f in fs if f.rule == "failed_oom")
    assert oom.confidence == "unknown" and "which" in oom.alternative and "not known" in oom.cause
    assert next(f for f in fs if f.rule == "within_noise").confidence == "high"
    assert next(f for f in fs if f.rule == "regressed").confidence == "low"


def test_known_memory_failures_are_named_with_their_doubt():
    for kind, conf in (("oom_device", "high"), ("oom_host", "high")):
        f = D.rule_failure(D.Signals(train={"state": "failed", "failure": {"kind": kind, "evidence": "e", "fix": "x"}}))
        assert f.rule == f"failed_{kind}" and f.confidence == conf and f.alternative


# ---------------------------------------------------------------------- RL without signal


def test_rl_rounds_where_every_group_passed_or_failed_have_no_signal():
    s = D.Signals(rl_steps=[{"step": 1, "tasks": 8, "flat_tasks": 6, "flat_all_passed": 1, "flat_all_failed": 5,
                             "masked": 2},
                            {"step": 2, "tasks": 4, "flat_tasks": 4, "flat_all_passed": 0, "flat_all_failed": 4}])
    f = D.rule_rl_flat(s)
    assert f and f.rule == "rl_no_signal" and f.kind == "data"
    assert f.evidence["flat_groups"] == 10 and f.evidence["task_groups"] == 12
    assert f.evidence["all_failed"] == 9 and f.evidence["rounds_without_signal"] == [2]
    assert "too hard" in f.cause and "tasks_prove" in f.next_step and "verifier" in f.alternative
    mixed = D.Signals(rl_steps=[{"step": 1, "tasks": 8, "flat_tasks": 2}])
    assert D.rule_rl_flat(mixed) is None and D.rule_rl_flat(D.Signals()) is None


def test_gather_finds_the_rl_rounds_on_the_job_record(tmp_path):
    from opentrain.kernel.project import Project

    p = Project(tmp_path)
    sid = p.store.create("session", {"title": "run"})["id"]
    p.store.create("job", {"session_id": sid, "kind": "train", "title": "Hack Hour RL ×2", "state": "failed",
                           "time": {"created": 1}, "result": None,  # noted while it ran, before it failed
                           "rl_steps": [{"step": 1, "tasks": 4, "flat_tasks": 4, "flat_all_passed": 4}]})
    s, seen = D.gather(p, sid)
    assert seen["rl_job"] and "rl_no_signal" in rules(D.diagnose(s))
