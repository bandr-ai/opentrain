"""The run doctor: every rule fires on the signal it reads, stays quiet without it, and the order is right."""

from __future__ import annotations

import json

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
    assert fs[0].evidence["no_edits"] == 3 and "sampling run on a few task_ids" in fs[0].next_step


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
    assert "pi" in f.next_step and "serve_tool_parser" in f.next_step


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
    f = D.rule_out_of_tokens(D.Signals(attempts=atts))
    assert f.kind == "budget" and f.evidence["out_of_tokens"] == 3 and f.evidence["max_tokens"] == [4096]
    assert f.next_step.startswith("Levers:") and "OPENTRAIN_TURN_TOKENS" in f.next_step


def test_budget_reads_the_sampling_counts_without_attempts():
    f = D.rule_out_of_tokens(D.Signals(sample={"attempts": 8, "ended": {"out_of_tokens": 5, "finished": 3}}))
    assert f and f.evidence["share"] == 0.62


def test_many_timeouts_say_how_the_time_went_and_the_levers():
    atts = [att(f"t{i}", end="timed_out", calls=[EDIT], error="timed out after 900s", model_seconds=8,
                tokens_out=300) for i in range(4)]
    f = D.rule_timeouts(D.Signals(attempts=atts))
    assert f.rule == "timeouts" and f.evidence["timed_out"] == 4 and f.evidence["limit_minutes"] == 15.0
    assert f.evidence["model_time_share_median"] == 0.8 and f.evidence["tokens_out_median"] == 300
    # only settings that exist; the per-attempt time is a setting, never an edit of the tasks' own task.toml
    assert "eval_agent_seconds" in f.next_step and "OPENTRAIN_EVAL_AGENT_SECONDS" in f.next_step
    assert "eval_workers" in f.next_step and "timeout_sec" not in f.next_step
    from opentrain.kernel import settings
    assert {"eval_agent_seconds", "eval_workers", "serve_max_model_len", "serve_extra_args"} <= set(settings.KNOWN)


def test_container_attempts_leave_model_time_and_tokens_unknown():
    from types import SimpleNamespace

    from opentrain.evals.sample import trial_attempt

    tr = SimpleNamespace(task_id="t1", error="timed out", graded=True, passed=False, seconds=900.0, tokens_in=None,
                         tokens_out=None, cost_usd=None, trial_dir=None, example=lambda _: None,
                         end_reason=lambda: "timed_out", patch=lambda: None, context=lambda _: ("whole", []))
    a = trial_attempt(tr, "m", "docker")
    assert a.model_seconds is None and a.tokens_out is None and a.end_reason == "timed_out"
    tr.tokens_out = 0
    assert trial_attempt(tr, "m", "docker").tokens_out == 0  # a reported 0 stays a measured 0


def test_unmeasured_model_time_is_left_out_not_read_as_zero():
    unknown = [att(f"t{i}", end="timed_out", calls=[EDIT], model_seconds=None, tokens_out=None) for i in range(3)]
    old_pi = [att(f"o{i}", end="timed_out", calls=[EDIT], tokens_out=50) for i in range(2)]  # saved 0.0, pi
    for atts in (unknown, old_pi):
        ev = D.rule_timeouts(D.Signals(attempts=atts)).evidence
        assert "model_time_share_median" not in ev and ev["model_time"] == "not measured for these attempts"
    ev = D.time_facts(D.Signals(attempts=unknown))
    assert "tokens_out_median" not in ev and ev["tokens_out_unknown"] == 3
    measured = [att(f"m{i}", end="timed_out", calls=[EDIT], scaffold=None, model_seconds=0.0) for i in range(2)]
    assert D.time_facts(D.Signals(attempts=measured))["model_time_share_median"] == 0.0  # direct runtime: a real 0


def test_unknown_tokens_are_not_counted_as_got_nothing_back():
    unknown = [att(f"t{i}", end="timed_out", error="timed out after 900s", tokens_out=None) for i in range(3)]
    assert D.rule_setup(D.Signals(attempts=unknown)).evidence["timed_out_no_tokens"] == 0
    mixed = unknown[:2] + [att("z", end="timed_out", error="timed out after 900s", tokens_out=0)]
    assert D.rule_setup(D.Signals(attempts=mixed)).evidence["timed_out_no_tokens"] == 1  # the measured zero only
    ev = D.rule_timeouts(D.Signals(attempts=mixed)).evidence
    assert ev["tokens_out_median"] == 0 and ev["tokens_out_unknown"] == 2


def test_every_budget_hit_is_its_own_finding_with_its_count():
    atts = ([att(f"o{i}", end="out_of_tokens", calls=[EDIT]) for i in range(4)]
            + [att(f"t{i}", end="timed_out", calls=[EDIT]) for i in range(3)]
            + [att(f"f{i}", calls=[EDIT]) for i in range(3)])
    by = {f.rule: f for f in D.diagnose(D.Signals(attempts=atts)) if f.kind == "budget"}
    assert set(by) == {"out_of_tokens", "timeouts"}
    assert by["out_of_tokens"].evidence["out_of_tokens"] == 4 and by["timeouts"].evidence["timed_out"] == 3
    assert by["out_of_tokens"].weight > by["timeouts"].weight


def test_timeouts_that_got_no_tokens_back_are_the_setup():
    atts = [att(f"t{i}", end="timed_out", error="timed out after 900s") for i in range(3)]
    f = D.rule_setup(D.Signals(attempts=atts))
    assert f and f.evidence["timed_out"] == 3 and f.evidence["timed_out_no_tokens"] == 3


def test_any_timeout_is_a_finding_ranked_by_the_share_it_explains():
    few = [att(f"t{i}", end="timed_out", calls=[EDIT]) for i in range(3)] + [att(f"f{i}", calls=[EDIT]) for i in range(7)]
    most = [att(f"t{i}", end="timed_out", calls=[EDIT]) for i in range(8)] + [att(f"f{i}", calls=[EDIT]) for i in range(2)]
    f3, f8 = D.rule_timeouts(D.Signals(attempts=few)), D.rule_timeouts(D.Signals(attempts=most))
    assert f3.rule == f8.rule == "timeouts"  # 3 of 10 is stated too: no share threshold decides what is a fact
    assert f3.evidence["share"] == 0.3 and f8.evidence["share"] == 0.8 and f3.weight < f8.weight


def test_budget_is_quiet_when_attempts_finish():
    s = D.Signals(attempts=[att(calls=[EDIT])] * 4)
    assert all(r(s) is None for r in (D.rule_out_of_tokens, D.rule_max_steps, D.rule_timeouts))


def test_max_steps_states_the_limit_from_the_attempts():
    atts = [att(f"t{i}", end="max_steps", calls=[EDIT], error="stopped after 60 steps without finishing")
            for i in range(2)]
    f = D.rule_max_steps(D.Signals(attempts=atts))
    assert f.evidence["max_steps"] == 2 and f.evidence["step_limit"] == [60] and f.next_step.startswith("Levers:")


def test_every_finding_offers_levers_and_the_report_says_the_order_is_a_ranking():
    p = "--- a/a.py\n+++ b/a.py\n-x = 1\n+x = 2\n"
    bad = [att(f"b{i}", calls=[("str_replace_editor", {"path": "a"}), ("bash", "{not json"), EDIT],
               results=["Tool str_replace_editor not found", "error: arguments are not valid JSON", "ok"])
           for i in range(3)]
    loop = att("loop", calls=[("bash", {"command": "pytest -x"})] * 4 + [EDIT])
    signals = [
        D.Signals(attempts=bad),
        D.Signals(attempts=[att(f"m{i}", end="max_steps", calls=[EDIT]) for i in range(2)]),
        D.Signals(version="v1", base=scores(30, 40), scores=scores(10, 40)),
        D.Signals(attempts=[att(patch=p, passed=True, calls=[EDIT]), att(patch=p, passed=False, calls=[EDIT])]),
        D.Signals(train={"state": "failed", "error": "worker preempted"}),
        D.Signals(attempts=[loop]),
    ]
    seen = set()
    for s in signals:
        for f in D.diagnose(s):
            assert f.next_step.startswith("Levers:"), (f.rule, f.next_step)
            seen.add(f.rule)
    assert {"format_mismatch", "max_steps", "regressed", "flaky_tests", "job_failed", "trajectory_patterns"} <= seen
    out = D.report(D.diagnose(signals[2]), {})
    assert "not a recommendation" in out["order"] and out["next_change"] == out["findings"][0]["next_step"]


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
    assert out["next_change"].startswith("Levers:")
    assert "run_doctor" in {t.name for t in train.tools()}
