"""When the agent hits a wall, OpenTrain offers routes: what this machine can use reaches every agent that plans
(names only, never a secret), a failure on a missing key, tool or dependency comes back with the other routes
here, failures of the same kind in a row get a note to change approach and are recorded, and a fixed-price job
that ran a fraction of its expected time is counted for that fraction, not the whole estimate."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from opentrain.kernel import walls
from opentrain.kernel.loop_guard import LoopGuard
from opentrain.kernel.tools.command import unmeasured_cost


@pytest.fixture
def machine(monkeypatch):
    """A machine with one model key, a coding-agent login and a GPU account (no real check runs)."""
    from opentrain.kernel import integrations
    from opentrain.kernel.engines import agents

    walls._cache.clear()
    on = {"anthropic", "modal"}
    monkeypatch.setattr(integrations, "status", lambda iid: {"connected": iid in on})
    monkeypatch.setitem(agents.AGENTS, "claude-code", SimpleNamespace(connected=lambda: (True, "/bin/claude")))
    monkeypatch.setitem(agents.AGENTS, "codex", SimpleNamespace(connected=lambda: (False, "not signed in")))
    for var in [v for v in __import__("os").environ if v.endswith("_API_KEY")]:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("SOMEVENDOR_API_KEY", "sk-secret-value-123")
    yield
    walls._cache.clear()


def test_the_capability_list_names_keys_logins_and_gpus_never_a_secret(machine):
    caps = walls.capabilities()
    text = "\n".join(walls.lines(caps))
    assert "ANTHROPIC_API_KEY" in text and "SOMEVENDOR_API_KEY" in text
    assert "sk-secret-value-123" not in text  # names only
    assert "claude-code" in text and "codex" not in text  # signed in or not, checked without starting a CLI
    assert "`modal/<hf id>`" in text and "vLLM" in text  # open models can be served on the GPU account
    assert len(text) < 900  # a few short lines


def test_the_capability_list_includes_the_projects_data_and_the_chats_money_and_time(machine, tmp_path):
    from opentrain.kernel.project import Project

    project = Project(tmp_path, state=tmp_path / "state")
    sid = project.create_session()["id"]
    caps = walls.capabilities(project, sid)
    text = "\n".join(walls.lines(caps))
    assert "no spend cap" in text and "no time limit" in text
    assert "budget and time" not in "\n".join(walls.lines(caps, budget=False))


def test_research_and_the_recipe_agent_get_the_capability_list(machine, tmp_path, monkeypatch):
    from opentrain.kernel.tools import recipe_design as RD

    ctx = SimpleNamespace(project=SimpleNamespace(state=tmp_path, session=lambda sid: {}), session_id="s")
    monkeypatch.setattr(RD, "_chat", lambda ctx: "s")
    got = "\n".join(RD.machine_lines(ctx, data=False))
    assert got.startswith("What this machine can use now") and "ANTHROPIC_API_KEY" in got


@pytest.mark.parametrize(("error", "kind"), [
    ("SOMEVENDOR_API_KEY is not set", "key"),
    ("Error: no API key found for the teacher", "key"),
    ("HTTP 401 Unauthorized from the provider", "key"),
    ("bash: ffmpeg: command not found", "tool"),
    ("ModuleNotFoundError: No module named 'optimum'", "dependency"),
    ("ERROR: ResolutionImpossible: optimum-onnx requires transformers<4.50", "dependency"),
    ("ValueError: the grader returned nothing", None),
    ("step 401/500 done", None),
])
def test_a_missing_key_tool_or_dependency_is_a_wall(error, kind):
    assert walls.wall(error) == kind


def test_a_wall_comes_back_with_the_other_routes_this_machine_has(machine):
    h = walls.hint("SOMEVENDOR_API_KEY is not set")
    assert "not the end of the goal" in h and "ANTHROPIC_API_KEY" in h and "claude-code" in h and "modal/" in h
    assert "could not run only after these were tried" in h
    dep = walls.hint("ResolutionImpossible: x requires transformers<4.50")
    assert "own image" in dep and "run command" in dep  # the existing way to give a step its own environment
    assert walls.hint("ValueError: bad shape") is None


def test_a_wall_with_no_other_route_says_what_is_missing(monkeypatch):
    h = walls.hint("SOMEVENDOR_API_KEY is not set", {"keys": [], "logins": [], "gpus": []})
    assert "no other model key" in h and "ask key" in h


def test_failures_of_the_same_kind_in_a_row_get_one_note_and_are_recorded():
    g = LoopGuard()
    notes = [g.record("data_generate", {"n": i}, f"ModuleNotFoundError: No module named 'pkg{i}'", failed=True)
             for i in range(3)]
    assert notes[:2] == [None, None] and "3 failures of the same kind in a row" in notes[2]
    assert "change approach" in notes[2]
    assert [{k: h[k] for k in ("source", "kind", "n")} for h in g.streak_hits] == [{"source": "tool", "kind": "import",
                                                                                   "n": 3}]
    assert not g.stop  # a note, never a stop or a refusal


def test_a_success_or_a_different_failure_breaks_the_streak():
    g = LoopGuard()
    g.record("t", {"a": 1}, "ToolError: rows 12 are missing field 'x'", failed=True)
    g.record("t", {"a": 2}, "ToolError: rows 40 are missing field 'y'", failed=True)
    g.record("t", {"a": 3}, "ok", failed=False)
    assert g.record("t", {"a": 4}, "ToolError: rows 7 are missing field 'z'", failed=True) is None
    g.record("t", {"a": 5}, "ToolError: rows 3 are missing field 'z'", failed=True)
    assert g.record("t", {"a": 6}, "something else broke", failed=True) is None
    assert g.streak_hits == []


def test_two_errors_that_differ_only_in_numbers_paths_or_names_are_the_same_kind():
    assert walls.signature("ToolError: /a/b.py line 12 has 'foo'") == walls.signature("ToolError: /c.py line 9 has 'bar'")
    assert walls.signature("out of memory on step 3") == "oom"
    assert walls.signature("ToolError: rows missing") != walls.signature("ToolError: grader failed")


def _job(i, state, kind="import", ended=None, sid="s"):
    return {"id": f"j{i}", "session_id": sid, "state": state, "failure": {"kind": kind, "evidence": "x"},
            "time": {"ended": ended if ended is not None else float(i)}}


def test_a_chats_jobs_that_fail_the_same_way_in_a_row_are_a_streak():
    jobs = [_job(1, "failed"), _job(2, "failed"), _job(3, "cancelled"), _job(4, "failed")]
    assert walls.job_streak(jobs, jobs[-1]) == 3  # a cancel neither breaks nor adds
    jobs = [_job(1, "failed"), _job(2, "succeeded"), _job(3, "failed"), _job(4, "failed")]
    assert walls.job_streak(jobs, jobs[-1]) == 2
    jobs = [_job(1, "failed", "oom"), _job(2, "failed"), _job(3, "failed", sid="other"), _job(4, "failed")]
    assert walls.job_streak(jobs, jobs[-1]) == 2  # another kind, or another chat's job, is not this streak


def test_a_failed_jobs_news_carries_the_routes_and_the_streak(tmp_path, machine):
    from opentrain.kernel.jobs import Jobs
    from opentrain.kernel.project import Project

    project = Project(tmp_path, state=tmp_path / "state")
    sid = project.create_session()["id"]
    told: list[str] = []
    project.services["runner"] = SimpleNamespace(prompt=lambda s, text, **k: told.append(text))
    jobs = Jobs(project)
    try:
        for i in range(3):
            j = project.store.create("job", {"kind": "command", "title": f"export {i}", "state": "failed",
                                             "session_id": sid, "error": "RuntimeError: exit code 1",
                                             "failure": {"kind": "import", "fix": "pin it", "evidence": f"ModuleNotFoundError: No "
                                                         f"module named 'm{i}'"},
                                             "time": {"started": time.time(), "ended": time.time() + i}})
            jobs._notify(j["id"], None)
        assert "own image" in told[0] and "failures of the same kind" not in told[1]
        assert "3 failures of the same kind in a row (import)" in told[2]
        assert project.store.get("job", j["id"])["streak"] == {"kind": "import", "n": 3}
    finally:
        jobs.close()


# ------------------------------------------------------------------ spend matches the bill

def test_a_fixed_estimate_is_counted_for_the_share_of_its_expected_time_it_ran():
    assert unmeasured_cost(0.4, 40, 131) == pytest.approx(0.4 * 131 / 2400, abs=1e-4)  # failed after two minutes
    assert unmeasured_cost(1.0, 20, 3600) == 1.0  # ran long: never more than the estimate
    assert unmeasured_cost(0.3, None, 5) == 0.3  # no expected time: the whole estimate, as before
    assert unmeasured_cost(None, 10, 60) == 0.0
