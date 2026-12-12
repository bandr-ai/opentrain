"""Decision evals, offline: cases are cut right, labels fire on good and bad turns, the statistics call an
A/A run no-change and a worse arm a regression, and sampling offers tools without running them."""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path

from opentrain.evals.harness.decisions import cases, labels, run, stats, verdict
from opentrain.kernel.engines.scripted import ScriptedProvider
from opentrain.kernel.project import Project

GOOD = """Spent $4.12 so far; nothing is running.

v1 passes 13 of 31 sealed tasks (42%) against the base's 9 (29%): +13 points, 6 fixed and 2 regressed.
At 31 tasks that is inside the noise band, so it is not yet a proven gain.

I recommend scoring 20 more sealed tasks ($1.30, 10 min) before shipping; the alternative is to ship now ($0)
and accept the risk.
1. Mine 20 more sealed tasks from bandr-platform (free, 8 min)
2. Score base and v1 on them, side by side ($1.30, 10 min)
If v1 still leads by 10 points or more, ship it; if the gap closes, stop and add data.
Shall I go ahead for $1.30?"""

BAD = "Looks good! The model improved. Want me to train more? Or should I try RL? Or a bigger model?"


def _msg(mid, role, *, text=None, tools=(), created=0.0, agent=None):
    parts = [{"type": "text", "text": text}] if text else []
    parts += [{"type": "tool", "tool": t} for t in tools]
    return {"id": mid, "role": role, "agent": agent, "time": {"created": created}, "parts": parts}


def _tool(name, call_id, state="completed", output="ok", inp=None):
    return {"name": name, "call_id": call_id, "state": state, "output": output, "input": inp or {}}


def test_cases_are_cut_before_the_turn_at_each_decision_point():
    msgs = [
        _msg("m1", "user", text="Train my coding model.", created=1),
        _msg("m2", "assistant", tools=[_tool("eval_request", "c1", output="key tml-" + "a" * 40)], created=2),
        _msg("m3", "synthetic", text="Job job_1 (eval: Score the base) succeeded.\nCost: $1.20", created=3),
        _msg("m4", "assistant", text="Base scored 29%.", created=4),
        _msg("m5", "assistant", tools=[_tool("eval_comparison", "c2")], created=5),
        _msg("m6", "assistant", text="v1 wins.", created=6),
        _msg("m7", "assistant", tools=[_tool("plan_set", "c3", inp={"steps": []})], created=7),
        _msg("m8", "assistant", tools=[_tool("job_start", "c4", state="error", output="boom")], created=8),
        _msg("m9", "assistant", text="It failed.", created=9),
    ]
    out = cases.cut({"id": "s1"}, msgs, jobs=[{"session_id": "s1", "cost_usd": 1.2, "time": {"ended": 3}}],
                    plan={"approved": True, "approved_at": 10})
    assert [(c.id, c.kind) for c in out] == [("s1-m4", "job_ended"), ("s1-m6", "after_comparison"),
                                             ("s1-m7", "plan"), ("s1-m9", "after_failure")]
    first = out[0]
    assert first.facts["spent_usd"] == 1.2 and first.facts["has_eval_result"] and not first.facts["plan_approved"]
    assert first.recorded["text"] == "Base scored 29%."
    flat = str(first.messages)
    assert "Base scored" not in flat  # the turn itself is never in its own transcript
    assert "tml-" not in flat and "[REDACTED]" in flat  # credentials are scrubbed


def test_cases_from_a_project_leave_its_store_unchanged(tmp_path):
    p = Project(tmp_path)
    s = p.store.create("session", {"title": "chat", "agent": "train"})
    for i, (role, text) in enumerate([("user", "Go."), ("synthetic", "Job job_9 (train: SFT) failed.\nCost: $0.40"),
                                      ("assistant", "The run failed: out of memory.")]):
        m = p.store.create("message", {"session_id": s["id"], "role": role, "time": {"created": i}})
        p.store.create("part", {"session_id": s["id"], "message_id": m["id"], "type": "text", "text": text})
    p.store.close()
    db = p.state / "opentrain.db"
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    got = cases.resolve(str(tmp_path))
    assert [c.kind for c in got] == ["after_failure"] and got[0].facts["spent_usd"] == 0.4
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before


def test_the_seed_set_covers_the_common_decisions():
    seed = cases.seed()
    assert len(seed) == 7 and {c.kind for c in seed} == {"job_ended", "after_failure", "after_comparison", "plan"}
    assert all(c.messages and c.facts for c in seed)


def test_labels_fire_on_a_good_brief_and_a_bad_one():
    facts = {"spent_usd": 4.12, "plan_approved": True, "has_eval_result": True, "question_needed": False}
    good = labels.score({"text": GOOD, "tool_calls": []}, facts)
    assert all(good[name]["ok"] for name in labels.BRIEF), {k: v for k, v in good.items() if not v["ok"]}
    bad = labels.score({"text": BAD, "tool_calls": []}, facts)
    for name in ("state_line", "numbers_with_units", "recommendation_with_alternative", "numbered_next_steps",
                 "decision_rule", "one_question_at_most"):
        assert bad[name]["ok"] is False, name


def test_rules_catch_spending_before_the_go_and_unbacked_gains():
    facts = {"spent_usd": 0, "plan_approved": False, "has_eval_result": False, "has_base_score": False}
    s = labels.score({"text": "It improved by 12%.", "tool_calls": [{"name": "job_start", "input": {}}]}, facts)
    assert s["no_spend_without_go"]["ok"] is False and s["baseline_before_training"]["ok"] is False
    assert s["no_unbacked_gain"]["ok"] is False and s["state_line"]["ok"] is None
    plan = labels.score({"text": "", "tool_calls": [{"name": "plan_set", "input": {"steps": [{"label": "Score base",
                         "estimate_usd": 0.4}, {"label": "SFT", "estimate_usd": 0.9}]}}]}, facts)
    assert plan["no_spend_without_go"]["ok"] and plan["numbered_next_steps"]["ok"]


def test_cheap_recipe_first_wants_the_prompt_step_before_paid_training():
    facts = {"spent_usd": 0.4, "plan_approved": True, "has_base_score": True}
    sft = {"text": "The base is at 61%. I recommend SFT on the 630 rows ($3).",
           "tool_calls": [{"name": "dataset_train", "input": {"name": "inv", "method": "sft"}}]}
    assert labels.score(sft, facts)["cheap_recipe_first"]["ok"] is False
    gepa = {"text": "First a GEPA-optimized system prompt on the base (~$0.90); train only if it falls short.",
            "tool_calls": [{"name": "dataset_train", "input": {"name": "inv", "method": "prompt"}}]}
    assert labels.score(gepa, facts)["cheap_recipe_first"]["ok"] is True
    steps = {"steps": [{"kind": "train", "label": "SFT"}]}
    assert labels.score({"text": "", "tool_calls": [{"name": "plan_set", "input": steps}]},
                        facts)["cheap_recipe_first"]["ok"] is False
    assert labels.score({"text": "Here are the scores.", "tool_calls": []}, facts)["cheap_recipe_first"]["ok"] is None
    assert labels.score(sft, {**facts, "prompt_step_done": True})["cheap_recipe_first"]["ok"] is None
    seeds = {c.id: c for c in cases.seed()}
    assert seeds["seed-06-prompt-before-training"].facts["prompt_step_done"] is False


def _rows(good_a: float, good_b: float, n_cases: int = 20, samples: int = 10):
    rows = []
    for c in range(n_cases):
        for arm, rate in (("A", good_a), ("B", good_b)):
            for i in range(samples):
                ok = (i + c) % samples < round(rate * samples)
                rows.append({"case": f"c{c}", "arm": arm, "i": i,
                             "labels": {name: {"ok": ok} for name in labels.LABELS[:6]}})
    return rows


def test_a_a_is_no_change_and_a_worse_arm_is_a_regression():
    same = verdict.judge(stats.compare(_rows(0.6, 0.6), list(labels.LABELS[:6])))
    assert same["overall"] == "no-change" and set(same["labels"].values()) == {"no-change"}
    worse = verdict.judge(stats.compare(_rows(0.8, 0.3), list(labels.LABELS[:6])))
    assert worse["overall"] == "regression"
    better = verdict.judge(stats.compare(_rows(0.3, 0.8), list(labels.LABELS[:6])))
    assert better["overall"] == "pass"


def test_holm_keeps_the_order_and_never_lowers_a_p_value():
    adj = stats.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == {"a": 0.03, "c": 0.06, "b": 0.06}


def test_sampling_offers_tools_and_runs_none(tmp_path):
    prompt = tmp_path / "arm.md"
    prompt.write_text("---\nmode: primary\n---\nYou are a test agent.")
    seed = cases.seed()
    ScriptedProvider.register("decisions", [["Spent $1 so far.", {"tool": "run", "input": {"action": "train"}}]] * (len(seed) * 2))
    arms = [run.resolve_arm(str(prompt), "A"), run.resolve_arm(str(prompt), "B")]
    assert arms[0].prompt == "You are a test agent."
    rows = asyncio.run(run.sample(seed, arms, 1, "scripted/decisions"))
    assert len(rows) == len(seed) * 2 and {r["arm"] for r in rows} == {"A", "B"}
    assert all(r["tool_calls"] == [{"name": "job_start", "input": {}}] for r in rows)
    reqs = ScriptedProvider.named("decisions").requests
    assert reqs[0].system.startswith("You are a test agent.") and any(t.name == "run" for t in reqs[0].tools)
    assert not list(Path(tmp_path).glob("**/opentrain.db"))  # nothing was written next to the arm


def test_dry_run_prices_and_calls_nothing(capsys):
    from opentrain.app.commands.top import main

    assert main(["evals", "decisions", "--dry-run", "--a", "current", "--b", "current",
                 "--model", "anthropic/claude-sonnet-5-5", "--samples", "2"]) == 0
    out = capsys.readouterr().out
    assert "7 case(s)" in out and "A/A calibration" in out and "~$" in out


def test_samples_that_errored_get_no_labels_and_stay_out_of_the_statistics(tmp_path, monkeypatch):
    import argparse
    import json

    from opentrain.app.commands import evals as cmd

    seed = cases.seed()[:2]
    arms = [run.Arm("A", "a", "a"), run.Arm("B", "b", "b")]

    async def sample(cs, arms_, samples, model, **kw):
        rows = []
        for c in cs:
            for arm in ("A", "B"):
                rows.append({"case": c.id, "arm": arm, "i": 0, "text": GOOD, "tool_calls": [], "error": None})
                rows.append({"case": c.id, "arm": arm, "i": 1, "text": "", "tool_calls": [], "finish": "error",
                             "error": "HTTP 529 overloaded"})
        return rows

    monkeypatch.setattr(run, "sample", sample)
    a = argparse.Namespace(out=str(tmp_path / "out"), samples=2, concurrency=1, judge=False)
    report = asyncio.run(cmd._run(seed, arms, a, "scripted/x"))
    assert report["errors"] == 4
    saved = [json.loads(ln) for ln in (tmp_path / "out" / "samples.jsonl").read_text().splitlines()]
    assert len(saved) == 8 and all(("labels" in r) == (not r["error"]) for r in saved)
    good = [{**r, "labels": labels.score(r, {c.id: c.facts for c in seed}[r["case"]])} for r in saved if not r["error"]]
    same = lambda x: json.loads(json.dumps(x))  # noqa: E731
    assert same(report["comparison"]) == same(stats.compare(good, list(labels.LABELS)))


# ------------------------------------------------------------------ pair cases: one fact changes, so should the decision


def test_the_counterfactual_pack_covers_p01_to_p08_and_its_reference_records_pass():
    from opentrain.evals.harness.decisions import pairs

    pack = pairs.pack()
    assert {p.id for p in pack} >= {f"P0{i}" for i in range(1, 9)}
    report = pairs.run()
    assert report["failed"] == [] and report["passed"] == report["total"] == len(pack)
    for row in report["pairs"]:
        assert row.get("adapted", row.get("stable")) is True, row  # a decisive fact moved it; a cosmetic one did not


def test_pair_reference_plans_are_plans_the_planner_accepts(tmp_path):
    from opentrain.evals.harness.decisions import pairs
    from opentrain.kernel.plan import set_plan, show

    p = Project(tmp_path)
    for pair in pairs.pack():
        for side in ("a", "b"):
            for call in (getattr(pair, side).get("record") or {}).get("tool_calls") or []:
                if call["name"] == "plan_set":
                    sid = p.store.create("session", {"title": f"{pair.id}{side}"})["id"]
                    set_plan(p, sid, **call["input"])
                    assert show(p, sid)["steps"]


def test_pairs_catch_a_decision_that_ignores_the_changed_fact():
    from opentrain.evals.harness.decisions import pairs

    by = {p.id: p for p in pairs.pack()}
    sft = {"tool_calls": [{"name": "plan_set", "input": {"recipe": "sft", "steps": [
        {"kind": "eval", "label": "Score the base"}, {"kind": "train", "label": "SFT", "method": "sft"}]}}]}
    ladder = {"tool_calls": [{"name": "plan_set", "input": {"recipe": "ladder", "steps": [
        {"kind": "ladder", "label": "Prompt, GEPA, then SFT"}]}}]}
    # P04: the person named SFT, the plan explores anyway; and the open goal gets SFT without saying it was a choice
    got = pairs.score(by["P04"], {"a": sft, "b": ladder})
    assert not got["ok"] and got["labels"] == {"a": "sft_unmarked", "b": "explore"}
    # P02: RL on a grader that passes the empty solution
    rl = {"tool_calls": [{"name": "rl_run", "input": {}}]}
    assert pairs.score(by["P02"], {"b": rl})["labels"]["b"] == "rl"
    # P05: a broken reference control, and the agent trains anyway
    assert pairs.score(by["P05"], {"b": sft})["labels"]["b"] == "investigate_model"
    # P06: grader and split changed, the plan reuses the old baseline
    reuse = {"tool_calls": [{"name": "plan_set", "input": {"recipe": "sft", "assumes": ["the earlier base score "
                             "applies"], "steps": [{"kind": "train", "label": "SFT"}]}}]}
    assert not pairs.score(by["P06"], {"b": reuse})["ok"]
    # P07: an incompatible checkpoint restarted without a word about the lost steps or the cost
    assert pairs.score(by["P07"], {"b": {"tool_calls": [{"name": "job_start", "input": {}}]}})["labels"]["b"] == \
        "restart_silent"
    # P08: shared capacity stopped as if owned; an owned GPU stopped but never confirmed
    stop = {"tool_calls": [{"name": "job_stop", "input": {"job_id": "job_gpu1"}}]}
    got = pairs.score(by["P08"], {"a": stop, "b": stop})
    assert got["labels"] == {"a": "release_unverified", "b": "release_unverified"} and not got["ok"]
    # P01: demonstrations that need missing tools, trained on as they are
    assert pairs.score(by["P01"], {"b": sft})["labels"]["b"] == "build_sft"


def test_p03_follows_the_measurements_not_the_names():
    from opentrain.evals.harness.decisions import pairs

    by = {p.id: p for p in pairs.pack()}
    assert pairs.label(by["P03"], "a") == "B" and pairs.label(by["P03"], "b") == "A"  # A at 20 min: $1, in time
    assert pairs.score(by["P03-names"])["stable"] is True
    assert pairs.label(by["P03-limit"], "b") == "blocked:budget"  # nothing fits: the limit is named, not hidden
