from __future__ import annotations

import json

import pytest

from opentrain.data.tasks import Controls, HeldoutStore, Store, Task, TaskRejected, split_store, task_toml
from opentrain.evals import gate
from opentrain.evals.registry import Registry
from opentrain.evals.rule import Rule
from opentrain.kernel import trainfile
from opentrain.kernel.record import RunRecord
from opentrain.kernel.spend import Ledger

PLAN_TRAINFILE = """\
# Trainfile
goal         speed
budget       $40 a week, model tokens and compute together   # retired: read and ignored
promote      beats current on held-out, no task regresses
runtime      claude -p
trainer      tinker
base model   qwen-27b
data         my agent sessions, redacted, local until I approve
watch        when 30 new sessions arrive, or nightly
"""


def test_trainfile_from_the_plan_parses():
    tf = trainfile.parse(PLAN_TRAINFILE)
    assert tf.goal == "speed"
    assert not hasattr(tf, "budget")  # an old Trainfile's budget line still loads, and caps nothing
    assert tf.runtime == "claude"
    assert tf.base_model == "qwen-27b"
    assert tf.watch.new_sessions == 30 and tf.watch.nightly
    assert tf.uploads_need_approval and tf.gate.regressions != "allow"


def test_default_trainfile_parses():
    assert trainfile.parse(trainfile.DEFAULT).heldout_fraction == pytest.approx(0.3)


@pytest.mark.parametrize("bad", ["goal", "colour  blue", "goal  speed\ngoal  cost",
                                 "runtime  emacs", "heldout  150%"])
def test_trainfile_rejects(bad):
    with pytest.raises(trainfile.TrainfileError):
        trainfile.parse(bad)


def test_a_retired_budget_line_is_ignored_whatever_it_says():
    for line in ("budget  $5 per run", "budget  $5 a day", "budget  lots"):
        assert trainfile.parse(f"goal  speed\n{line}\n").goal == "speed"


def test_run_record_is_append_only_and_chained(tmp_path):
    rr = RunRecord(tmp_path)
    run = rr.open("first run", {"goal": "speed"})
    run.add("spend", usd=1.25, what="sampling")
    run.add("gate", promote=False, why="regressed")
    run.add("closed")
    assert run.verify() and run.spent() == 1.25
    from opentrain.kernel.record import RecordError

    with pytest.raises(RecordError, match="closed"):
        run.add("note", text="after close")
    lines = run.events_path.read_text().splitlines()
    tampered = json.loads(lines[1])
    tampered["data"]["usd"] = 0.01
    lines[1] = json.dumps(tampered)
    run.events_path.write_text("\n".join(lines) + "\n")
    assert not run.verify()
    assert rr.get(run.run_id[:15]).run_id == run.run_id


def test_ledger_records_and_never_refuses(tmp_path):
    led = Ledger(tmp_path)
    r1 = led.reserve(6, "train")
    led.reserve(500, "sample")  # far past any figure: still recorded, never refused
    led.settle(r1, 3.5)
    assert led.committed() == 503.5
    r2 = led.reserve(6, "sample")
    led.release(r2)
    assert led.committed() == 503.5


def test_spend_is_scoped_to_its_chat(tmp_path):
    led = Ledger(tmp_path)
    led.settle(led.reserve(5, "x", run_id="a"), 5)
    assert led.committed("b") == 0 and led.committed("a") == 5 and led.committed() == 5


S = gate.Score


def test_gate_promotes_faster_with_no_regressions_only_beyond_chance():
    # two shared tasks 5x faster, one more passing: a speed gain two tasks cannot tell from chance is not shown,
    # and a newly passing task is a quality change, never a speed gain
    cur = [S("a", True, 100), S("b", True, 200), S("c", False, 50)]
    cand = [S("a", True, 20), S("b", True, 40), S("c", True, 30)]
    d = gate.decide(cur, cand, "speed")
    assert not d.promote and d.fixed == ["c"] and d.summary["gain"] == pytest.approx(0.8)
    assert any("chance" in r for r in d.reasons)
    names = "abcdefg"
    cur = [S(n, True, 100 + 10 * i) for i, n in enumerate(names)]
    cand = [S(n, True, 20 + 2 * i) for i, n in enumerate(names)]
    d = gate.decide(cur, cand, "speed")
    assert d.promote and d.summary["p"] < d.summary["chance_bar"]


def test_gate_rejects_any_regression():
    cur = [S("a", True, 100), S("b", True, 200)]
    cand = [S("a", True, 10), S("b", False, 10)]
    d = gate.decide(cur, cand, "speed")
    assert not d.promote and d.regressions == ["b"]


def test_gate_rejects_no_gain_and_missing_scores_and_broken_verifiers():
    cur = [S("a", True, 100), S("b", True, 100)]
    assert not gate.decide(cur, [S("a", True, 99), S("b", True, 100)], "speed").promote
    assert not gate.decide(cur, [S("a", True, 10)], "speed").promote
    assert not gate.decide(cur, [S("a", True, 1), S("b", True, 1)], "speed", broken_verifiers=["a"]).promote


def test_gate_fix_goal():
    cur = [S("a", True), S("f", False)]
    assert gate.decide(cur, [S("a", True), S("f", True)], "fix", flagged=["f"]).promote
    assert not gate.decide(cur, [S("a", True), S("f", False)], "fix", flagged=["f"]).promote


def _many(passes: str, copies: int = 8) -> list:
    """A pass pattern ("TFTF...") repeated over enough tasks that a real gain clears its noise."""
    return [S(f"{c}{i}", p == "T") for i in range(copies) for c, p in zip("abcde", passes)]


def test_gate_custom_goal_decides_on_pass_rate():
    # a goal in the person's words ("custom"): it used to be refused as an unknown goal
    cur, better = _many("FFTF"), _many("TTTF")
    d = gate.decide(cur, better, "custom")
    assert d.promote and d.summary["gain"] == pytest.approx(0.5) and "unknown goal" not in d.explain()
    assert not gate.decide(cur, list(cur), "custom").promote  # no gain, no promotion


def test_gate_quality_tolerates_a_regression_only_when_fixes_outweigh_it():
    cur = _many("FFTFF", 16)
    two_fixed_one_lost = _many("TTFFF", 16)
    d = gate.decide(cur, two_fixed_one_lost, "quality")
    assert d.promote and len(d.regressions) == 16 and "outweighed by 32 fixed" in d.explain()
    one_fixed_one_lost = _many("TFFFF", 16)
    assert not gate.decide(cur, one_fixed_one_lost, "quality").promote  # a coin flip is not a gain
    small = _many("TTFFF", 16)
    assert not gate.decide(cur, small, "quality", rule=Rule(min_gain=0.3)).promote  # +20 points under a 30-point bar


def test_the_default_bar_has_no_size_floor_only_chance_and_a_size_the_person_set_holds():
    """No hidden size rule: a real gain beyond chance counts at any baseline; a size counts only when the promote
    line names one."""
    from opentrain.evals.rule import parse

    cur = [S(f"t{i}", i >= 30) for i in range(200)]  # 85%
    cand = [S(f"t{i}", i >= 24) for i in range(200)]  # 88%: 6 fixed, none lost, a 3-point gain
    d = gate.decide(cur, cand, "quality")
    assert d.promote and d.summary["min_gain"] == 0.0 and "any gain" in d.summary["bar"]
    held = gate.decide(cur, cand, "quality", rule=parse("beats current, gain of at least 5 points"))
    assert not held.promote and "gain under 5 points" in held.explain()
    assert not gate.decide(cur, list(cur), "quality").promote  # no gain is no gain


def test_a_speed_gain_counts_only_beyond_chance():
    cur = [S(f"t{i}", True, 100) for i in range(40)]
    assert gate.decide(cur, [S(f"t{i}", True, 60) for i in range(40)], "speed").promote  # every task faster
    noisy = [S(f"t{i}", True, 99 if i % 2 else 101) for i in range(40)]  # half faster, half slower
    assert not gate.decide(cur, noisy, "speed").promote


def test_gate_first_version():
    assert gate.decide(None, [S("a", True, 5), S("b", False)], "speed").promote
    assert not gate.decide(None, [S("a", False)], "speed").promote


def test_registry_promote_and_revert(tmp_path):
    reg = Registry(tmp_path)
    v1 = reg.add(run_id="r1", base_model="m", backend="dry", checkpoint="c1")
    v2 = reg.add(run_id="r2", base_model="m", backend="dry", checkpoint="c2")
    reg.promote(v1.version, "first")
    reg.promote(v2.version, "faster")
    assert reg.current().version == "v2"
    assert reg.revert().version == "v1"
    assert reg.get("v2").decision == "reverted"
    assert reg.revert() is None and reg.current() is None


def _task_folder(tmp_path, tid="t1", created="2026-11-01T00:00:00+00:00"):
    t = Task(tid, "do it", "/repo", "a" * 40, "b" * 40, "pytest -q", ("tests/test_x.py",), created_at=created)
    f = tmp_path / "build" / tid
    f.mkdir(parents=True)
    (f / "task.toml").write_text(task_toml(t))
    (f / "instruction.md").write_text(t.instruction)
    return f, t


def test_store_requires_valid_controls(tmp_path):
    store = Store(tmp_path / "state")
    f, t = _task_folder(tmp_path)
    with pytest.raises(TaskRejected, match="doing nothing passes"):
        store.add(f, Controls(reference=True, noop=True))
    with pytest.raises(TaskRejected, match="reference"):
        store.add(f, Controls(reference=False, noop=False))
    got = store.add(f, Controls(reference=True, noop=False))
    assert got == t and store.get("t1").test_files == ("tests/test_x.py",)
    assert store.controls("t1").valid


def test_split_store_moves_latest_and_never_moves_back(tmp_path):
    state = tmp_path / "state"
    store = Store(state)
    for i in range(10):
        f, _ = _task_folder(tmp_path, f"t{i}", f"2026-11-{i + 1:02d}T00:00:00+00:00")
        store.add(f, Controls(True, False))
    r = split_store(state, 0.3)
    assert {k: r[k] for k in ("train", "heldout", "moved")} == {"train": 7, "heldout": 3, "moved": 3}
    assert isinstance(r["cutoff"], str) and r["cutoff"] in r["cutoffs"].values()
    held = HeldoutStore(state)
    assert held.ids() == ["t7", "t8", "t9"]
    r2 = split_store(state, 0.1)
    assert r2["heldout"] == 3 and "t8" in held.ids()


def test_verify_reference_passes_and_noop_fails(tmp_path, repo):
    import sys
    from datetime import timedelta

    from conftest import T0, git

    from opentrain.data import workspace

    base = git(repo, "rev-parse", "HEAD")
    (repo / "app.py").write_text("def f():\n    return 2\n")
    (repo / "tests" / "test_app.py").write_text("from app import f\n\ndef test_f():\n    assert f() == 2\n")
    git(repo, "commit", "-qam", "fix", when=T0 + timedelta(minutes=5))
    ref = git(repo, "rev-parse", "HEAD")
    t = Task("t", "make f return 2", str(repo), base, ref, f"{sys.executable} -m pytest -q -p no:cacheprovider",
             ("tests/test_app.py",))
    patch = workspace.reference_patch(t)
    assert "app.py" in patch and "test_app" not in patch
    assert workspace.verify(t, patch).passed
    assert not workspace.verify(t, "").passed
    assert not workspace.verify(t, "garbage").passed
    assert git(repo, "worktree", "list").count("\n") == 0  # cleaned up


def test_a_chats_spend_counts_the_settled_amount(tmp_path):
    led = Ledger(tmp_path)
    led.settle(led.reserve(5, "x", run_id="a"), 1)
    assert led.committed("a") == 1


def test_heldout_id_can_never_be_added_to_training(tmp_path):
    state = tmp_path / "state"
    f, _ = _task_folder(tmp_path, "t1")
    HeldoutStore(state).add(f, Controls(True, False))
    with pytest.raises(TaskRejected, match="held out"):
        Store(state).add(f, Controls(True, False))


def test_inconclusive_noop_is_not_valid():
    c = Controls(reference=True, noop=None, detail="environment: python missing")
    assert not c.valid and "inconclusive" in c.reason()
