"""The personal eval: one seal for every track, aimed by the person, never trained on."""

from __future__ import annotations

import subprocess
from datetime import UTC, datetime, timedelta

from opentrain.data.datasets import Datasets
from opentrain.data.tasks import repo_identity
from opentrain.data.traces import Step, ToolUse, Trace
from opentrain.evals import personal as pe

T0 = datetime(2026, 11, 1, tzinfo=UTC)


def _repo(tmp_path, name="app"):
    r = tmp_path / name
    (r / "src").mkdir(parents=True)
    (r / "src" / "a.py").write_text(f"x = 1  # {name}\n")  # a different first commit: a different project
    subprocess.run(["git", "init", "-q", str(r)], check=True)
    subprocess.run(["git", "-C", str(r), "-c", "user.name=t", "-c", "user.email=t@e", "add", "."], check=True)
    subprocess.run(["git", "-C", str(r), "-c", "user.name=t", "-c", "user.email=t@e", "commit", "-qm", "init"],
                   check=True)
    return r


def _trace(i, repo, day=None):
    t0 = T0 + timedelta(days=i if day is None else day)
    tools = [ToolUse(f"e{i}", "Edit", "edit", {"path": str(repo / "src/a.py"), "old": "1", "new": "2"}),
             ToolUse(f"b{i}", "Bash", "shell", {"command": f"cd {repo} && pytest -q tests/test_a.py"})]
    return Trace(f"{repo.name}-t{i}", "claude-code", f"/logs/t{i}.jsonl", str(repo), t0, t0,
                 steps=[Step("user", f"Make the login page remember the last email ({i})", at=t0),
                        Step("agent", "", tools=tools, at=t0)])


def _state(tmp_path):
    d = tmp_path / "state"
    d.mkdir(exist_ok=True)
    return d


def test_one_cutoff_per_repo_seals_the_same_work_in_every_track(tmp_path):
    repo, state = _repo(tmp_path), _state(tmp_path)
    r = pe.build(state, [_trace(i, repo) for i in range(10)], fraction=0.3)
    cut = pe.cutoffs(state)[repo_identity(str(repo))]
    assert cut == T0 + timedelta(days=7)  # the newest 3 of 10 sessions
    held = {f"{repo.name}-t{i}" for i in (7, 8, 9)}
    assert pe.sealed_sessions(state) == held and r["sealed_sessions"] == 3
    # a task from the same repo after the cutoff is sealed by the same date
    assert pe.is_sealed(pe.cutoffs(state), repo_identity(str(repo)), T0 + timedelta(days=8, hours=1))
    assert not pe.is_sealed(pe.cutoffs(state), repo_identity(str(repo)), T0 + timedelta(days=6))


def test_once_sealed_always_sealed_and_frozen_after_training(tmp_path, monkeypatch):
    repo, state = _repo(tmp_path), _state(tmp_path)
    ident = repo_identity(str(repo))
    days = [T0 + timedelta(days=i) for i in range(10)]
    first = pe.ensure_cutoffs(state, {ident: days}, 0.3)[ident]
    # more recent work never moves the cutoff later: what was sealed stays sealed
    later = pe.ensure_cutoffs(state, {ident: days + [T0 + timedelta(days=30 + i) for i in range(20)]}, 0.3)[ident]
    assert later == first
    # older work may move it earlier while nothing is trained ...
    older = [T0 - timedelta(days=40 - i) for i in range(40)]
    assert pe.ensure_cutoffs(state, {ident: older + days}, 0.3)[ident] < first
    # ... and never once a model has been trained
    moved = pe.cutoffs(state)[ident]
    monkeypatch.setattr(pe, "_trained", lambda s: True)
    assert pe.ensure_cutoffs(state, {ident: [T0 - timedelta(days=400 - i) for i in range(300)]}, 0.3)[ident] == moved


def test_focus_keeps_only_the_repos_the_person_cares_about(tmp_path):
    a, b, state = _repo(tmp_path, "app"), _repo(tmp_path, "scratch"), _state(tmp_path)
    pe.set_focus(state, about="my web app's backend", repos=[str(a)], rules=["no new dependencies"])
    r = pe.build(state, [_trace(i, a) for i in range(6)] + [_trace(i, b) for i in range(6)], fraction=0.3)
    assert r["sessions"] == 6
    assert all(s.startswith("app-") for s in pe.sealed_sessions(state))


def test_the_persons_own_items_are_sealed_and_judged_by_their_rules(tmp_path):
    state = _state(tmp_path)
    pe.set_focus(state, rules=["keep diffs small", "never add a dependency"])
    out = pe.add_items(state, [{"prompt": "How do I run the api tests?", "reference": "cd api && uv run pytest"},
                               {"prompt": "Where is billing retried?"}])
    ds = Datasets(state)
    assert out["sealed"] == 2 and not ds.rows("personal-custom")
    rubric = ds.meta("personal-custom")["grader"]["rubric"]
    assert "keep diffs small" in rubric and "never add a dependency" in rubric


def test_sealed_period_is_never_trained_on(tmp_path):
    """A trace example from a repo's sealed period is left out of training, whatever track sealed it."""
    import json

    from opentrain.kernel.tools.coding import trace_examples

    repo, state = _repo(tmp_path), _state(tmp_path)
    pe.ensure_cutoffs(state, {repo_identity(str(repo)): [T0 + timedelta(days=i) for i in range(10)]}, 0.3)
    (state / "traces").mkdir()
    rows = [{"messages": [{"role": "user", "content": "do it"}, {"role": "assistant", "content": "done"}],
             "meta": {"trace": f"t{i}", "request": 0, "repo": str(repo),
                      "at": (T0 + timedelta(days=i)).isoformat()}} for i in (2, 8)]
    (state / "traces" / "examples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    review: list = []
    trace_examples(state, review=review, min_score=0)
    out = {r["ex"]["meta"]["trace"]: r for r in review}
    assert out["t8"]["out"] == "in the personal eval's sealed period" and out["t8"]["sealed"]
    assert not out["t2"]["sealed"]


def test_report_says_which_tracks_can_be_trusted(tmp_path):
    repo, state = _repo(tmp_path), _state(tmp_path)
    pe.build(state, [_trace(i, repo) for i in range(10)], fraction=0.3)
    r = pe.report(state)
    assert set(r["tracks"]) >= {"tasks", "files", "command"}
    assert r["tracks"]["files"]["sealed"] == 3 and r["tracks"]["files"]["trust"] == "too small"
    assert "Focus not set" in r["verdict"] and r["cutoffs"]


def _tasks(state, tmp_path, repo, n, *, start=0, sealed=False, prefix=None):
    from opentrain.data.tasks import Controls, HeldoutStore, Store, Task, task_toml

    for i in range(start, start + n):
        tid = f"{prefix or repo.strip('/')}-{i}"
        t = Task(tid, "do it", repo, "a" * 40, "b" * 40, "pytest -q", ("tests/test_x.py",),
                 created_at=(T0 + timedelta(days=i)).isoformat())
        f = tmp_path / "build" / tid
        f.mkdir(parents=True)
        (f / "task.toml").write_text(task_toml(t))
        (f / "instruction.md").write_text(t.instruction)
        (HeldoutStore(state) if sealed else Store(state)).add(f, Controls(True, False))


def test_pooled_split_lets_one_repo_dominate_and_the_report_says_so(tmp_path):
    from opentrain.data.tasks import split_store

    state = _state(tmp_path)
    _tasks(state, tmp_path, "/big", 40)
    _tasks(state, tmp_path, "/small", 4)
    r = split_store(state, 0.3)
    assert r["heldout"] == 13 and "balance" not in r  # 12 from big, 1 from small
    rep = pe.report(state)
    assert rep["tracks"]["tasks"]["repos"]["big"] == {"sealed": 12, "training": 28}
    assert rep["tracks"]["tasks"]["repos"]["small"] == {"sealed": 1, "training": 3}
    assert rep["tracks"]["tasks"]["balance"] == "pooled"
    assert "12 of 13 sealed tasks are from big" in rep["verdict"] and "balance equal" in rep["verdict"]


def test_equal_balance_caps_each_repos_share_and_never_unseals(tmp_path):
    from opentrain.data.tasks import HeldoutStore, split_store

    state = _state(tmp_path)
    _tasks(state, tmp_path, "/big", 40)
    _tasks(state, tmp_path, "/small", 4)
    _tasks(state, tmp_path, "/old", 10, sealed=True)  # sealed before the balance was set: stays sealed
    _tasks(state, tmp_path, "/old", 2, start=10)
    pe.set_focus(state, about="all repos matter the same", balance="equal")
    r = split_store(state, 0.3)
    share = r["balance"]["share_per_repo"]
    assert share == 6  # 30% of 56 tasks over 3 repos
    held = HeldoutStore(state).ids()
    big = sorted((t for t in held if t.startswith("big-")), key=lambda t: int(t.split("-")[1]))
    assert big == [f"big-{i}" for i in range(34, 40)]  # its newest six, no more
    assert r["balance"]["held_back"] == {"big": 6, "old": 2} and sum(t.startswith("small-") for t in held) == 1
    assert sum(t.startswith("old-") for t in held) == 10  # over its share already: nothing moved back or added
    rep = pe.report(state)
    assert rep["focus"]["balance"] == "equal" and "sealed tasks are from" not in rep["verdict"]


def test_equal_balance_adds_the_mean_of_per_repo_pass_rates(tmp_path):
    from opentrain.evals.gate import Score

    state = _state(tmp_path)
    _tasks(state, tmp_path, "/big", 4, sealed=True)
    _tasks(state, tmp_path, "/small", 1, sealed=True)
    scores = [Score("big-0", True), Score("big-1", True), Score("big-2", True), Score("big-3", True),
              Score("small-0", False), Score("big-9", False, graded=False)]
    assert pe.repo_scores(state, scores) == {"pass_rate_by_repo": {"big": 1.0, "small": 0.0}}
    pe.set_focus(state, balance="equal")
    out = pe.repo_scores(state, scores)
    assert out["macro_pass_rate"] == 0.5  # pooled would say 0.8: four of five tasks are big's


def test_two_repos_with_one_folder_name_are_scored_apart(tmp_path):
    from opentrain.data.tasks import repo_identity
    from opentrain.evals.gate import Score

    state = _state(tmp_path)
    company, personal = _repo(tmp_path, "work/company/sdk"), _repo(tmp_path, "work/personal/sdk")
    _tasks(state, tmp_path, str(company), 2, sealed=True, prefix="company")
    _tasks(state, tmp_path, str(personal), 1, sealed=True, prefix="personal")
    pe.set_focus(state, balance="equal")
    out = pe.repo_scores(state, [Score("company-0", False), Score("company-1", False), Score("personal-0", True)])
    a, b = f"sdk ({repo_identity(str(company))[-6:]})", f"sdk ({repo_identity(str(personal))[-6:]})"
    assert out == {"pass_rate_by_repo": {a: 0.0, b: 1.0}, "macro_pass_rate": 0.5}  # pooled into one "sdk": 0.33


def test_store_mix_keeps_two_repos_with_one_folder_name_apart(tmp_path):
    from opentrain.data.tasks import repo_identity, store_mix

    state = _state(tmp_path)
    company, personal = _repo(tmp_path, "work/company/sdk"), _repo(tmp_path, "work/personal/sdk")
    _tasks(state, tmp_path, str(company), 2, sealed=True, prefix="company")
    _tasks(state, tmp_path, str(company), 3, start=2, prefix="company")
    _tasks(state, tmp_path, str(personal), 1, prefix="personal")
    by_repo = store_mix(state)["by_repo"]
    assert by_repo == {f"sdk ({repo_identity(str(company))[-6:]})": {"sealed": 2, "training": 3},
                       f"sdk ({repo_identity(str(personal))[-6:]})": {"sealed": 0, "training": 1}}


def test_equal_balance_caps_two_repos_with_one_folder_name_apart(tmp_path):
    from opentrain.data.tasks import repo_identity, split_store

    state = _state(tmp_path)
    company, personal = _repo(tmp_path, "work/company/sdk"), _repo(tmp_path, "work/personal/sdk")
    _tasks(state, tmp_path, str(company), 20, prefix="company")
    _tasks(state, tmp_path, str(personal), 4, prefix="personal")
    pe.set_focus(state, balance="equal")
    r = split_store(state, 0.5)
    assert r["balance"]["share_per_repo"] == 6  # half of 24 tasks over two repos, not one "sdk" with 24
    assert r["balance"]["held_back"] == {f"sdk ({repo_identity(str(company))[-6:]})": 4}


def test_balance_is_set_through_the_focus_step(tmp_path):
    from types import SimpleNamespace

    import pytest

    from opentrain.kernel.tool import ToolError
    from opentrain.kernel.tools.coding import personal_eval

    state = _state(tmp_path)
    ctx = SimpleNamespace(project=SimpleNamespace(state=state))
    out = personal_eval(ctx, step="focus", balance="equal")
    assert out["focus"]["balance"] == "equal" and pe.spec(state)["balance"] == "equal"
    with pytest.raises(ToolError, match="balance is one of"):
        personal_eval(ctx, step="focus", balance="weighted")
    assert pe.spec(state)["balance"] == "equal"
