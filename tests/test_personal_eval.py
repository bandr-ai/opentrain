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
