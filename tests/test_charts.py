"""The curves a job keeps on its record, and the chart a built-in trainer's job starts with."""

from types import SimpleNamespace

import pytest

from opentrain.kernel import charts
from opentrain.kernel.jobs import JobContext, Jobs
from opentrain.kernel.project import Project
from opentrain.kernel.tools.command import _Progress
from opentrain.kernel.tools.train import job_charts, job_status


def _rl(signal: float) -> dict:
    xs = [i / 9 for i in range(10)]
    return {"method": "rl", "curve": [[x, 0.0] for x in xs], "reward_curve": [[x, 0.3] for x in xs],
            "series": {"signal": [[x, signal] for x in xs], "kl": [[x, 0.01] for x in xs]}}


def test_rl_leads_with_reward_and_no_chart_is_added_for_a_verdict_on_a_curve():
    assert charts.recommend(_rl(0.6))["live"] == ["reward"]
    rec = charts.recommend(_rl(0.02))
    assert rec["live"] == ["reward"] and "warnings" not in rec  # a low signal is a number the agent reads
    assert rec["metrics"][:3] == ["reward", "signal", "kl"]


def test_a_rising_validation_loss_is_reported_as_its_trend_not_a_warning():
    job = {"method": "sft", "curve": [[i / 9, 2 - i * 0.2] for i in range(10)],
           "series": {"val_loss": [[0.1, 2.0], [0.3, 1.5], [0.5, 1.4], [0.7, 1.5], [0.9, 1.7]]}}
    rec = charts.recommend(job)
    assert rec["live"] == ["loss"] and "warnings" not in rec
    assert "val_loss" not in rec["metrics"]  # drawn on the loss chart
    rows = charts.for_agent(job)["series"]
    assert rows["val_loss"]["trend_window"] == 2 and rows["val_loss"]["trend_first_mean"] == 1.75
    assert rows["val_loss"]["trend_recent_mean"] == 1.6 and rows["loss"]["trend_change"] < 0
    assert not any("why" in r or "verdict" in r for r in rows.values())


@pytest.fixture
def ctx(tmp_path):
    p = Project(tmp_path)
    p.services["jobs"] = Jobs(p)
    sid = p.store.create("session", {"title": "t"})["id"]
    job = p.store.create("job", {"session_id": sid, "kind": "train", "title": "rl", "state": "succeeded", **_rl(0.02)})
    return SimpleNamespace(project=p, session_id=sid), job["id"]


def test_the_agent_sees_every_series_and_what_is_shown(ctx):
    c, jid = ctx
    seen = job_status(c, jid)["charts"]
    assert seen["series"]["signal"]["latest"] == 0.02 and seen["shown"] == ["reward"]
    view = [{"kind": "line", "x": "progress", "y": ["signal", "kl"], "title": "Is the grader being gamed?"}]
    job_charts(c, jid, view=view)
    assert job_status(c, jid)["charts"]["shown"] == view


def test_a_scripts_own_numbers_have_no_headline_chart_until_the_agent_draws_one():
    """The first number a script happened to print was charted as if it were the point of the run."""
    job = {"series": {"gen_s": [[0.0, 1.0], [0.1, 2.0]], "audio_s": [[0.0, 1.0], [0.1, 2.0]]}}
    assert charts.recommend(job)["live"] == []


def test_a_curve_keeps_the_whole_run_not_its_last_200_readings():
    pts: list = []
    for i in range(1, 5001):
        pts = charts.keep(pts, [i / 5000, 5.0 if i == 1 else 1.0, {"step": i}])
    steps = [p[2]["step"] for p in pts]
    assert len(pts) == charts.CURVE_MAX and steps[0] == 1 and pts[0][1] == 5.0 and steps[-1] == 5000
    assert max(b - a for a, b in zip(steps, steps[1:])) <= 4 * 5000 / charts.CURVE_MAX


def test_a_scripts_own_numbers_become_series(ctx):
    c, jid = ctx
    jc = JobContext(c.project.services["jobs"], jid)
    prog = _Progress(jc, c.project.directory, None, None, None)
    prog.line("epoch 1 OPENTRAIN_METRIC wer=0.21 mos=3.9")
    prog.line("OPENTRAIN_METRIC wer=0.18")
    series = c.project.store.get("job", jid)["series"]
    assert [p[1] for p in series["wer"]] == [0.21, 0.18] and [p[1] for p in series["mos"]] == [3.9]


def test_each_reading_knows_its_step_epoch_round_and_time_so_any_can_be_the_x_axis():
    job = {"method": "sft", "epochs": 3, "time": {"started": 100.0}}
    assert charts.where(job, "step 20/60; ~$0.10", {"val_loss": 1.2}, now=160.0) == {"step": 20, "epoch": 1.0, "t": 60.0}
    assert charts.where({"method": "rejection"}, "", {"round": 2, "solved": 0.4}) == {"round": 2}
    sft = {"method": "sft", "curve": [[i / 4, 2 - i * 0.1, {"step": i * 15, "epoch": i * 0.75, "t": i}] for i in range(5)]}
    assert charts.axes_of(sft) == ["progress", "step", "epoch", "time"] and charts.recommend_x(sft) == "epoch"
    one = {"method": "sft", "curve": [[i / 4, 2.0, {"step": i, "epoch": i / 4}] for i in range(5)]}
    assert charts.recommend_x(one) == "step"  # a single epoch reads better in steps
    assert charts.recommend_x({"method": "rl", "reward_curve": [[0.1, 0.3], [0.2, 0.4]]}) == "progress"  # older run


def test_a_scripts_step_line_sets_the_x_axis_rather_than_becoming_a_chart(tmp_path):
    p = Project(tmp_path)
    p.services["jobs"] = Jobs(p)
    sid = p.store.create("session", {"title": "t"})["id"]
    job = p.store.create("job", {"session_id": sid, "kind": "command", "title": "x", "state": "running",
                                 "time": {"started": 0.0}})
    JobContext(p.services["jobs"], job["id"]).metrics({"step": 412, "reward": 0.77})
    j = p.store.get("job", job["id"])
    assert list(j["series"]) == ["reward"] and j["series"]["reward"][0][2]["step"] == 412


def test_a_metric_in_pythons_exponent_format_is_read_whole(ctx):
    """1.5e+01 is how Python prints 15.0 in exponent form: read without its "+", it was charted as 1.5."""
    c, jid = ctx
    prog = _Progress(JobContext(c.project.services["jobs"], jid), c.project.directory, None, None, None)
    prog.line("OPENTRAIN_METRIC loss=1.5e+01 lr=2e-05 acc=3E2")
    series = c.project.store.get("job", jid)["series"]
    assert [series[k][0][1] for k in ("loss", "lr", "acc")] == [15.0, 2e-05, 300.0]


def test_a_running_job_says_its_result_will_wake_the_chat(tmp_path):
    """The fact that stops polling: a running job's result wakes the chat when it ends. The view is always whole."""
    from opentrain.kernel.tools.train import RUNNING_NOTE

    p = Project(tmp_path)
    p.services["jobs"] = Jobs(p)
    sid = p.store.create("session", {"title": "t"})["id"]
    jid = p.store.create("job", {"session_id": sid, "kind": "train", "title": "sft", "state": "running",
                                 "progress": 0.31, **_rl(0.5)})["id"]
    c = SimpleNamespace(project=p, session_id=sid)
    for _ in range(2):
        got = job_status(c, jid)
        assert got["note"] == RUNNING_NOTE and "charts" in got
    p.store.update("job", jid, {"state": "succeeded", "progress": 1.0})
    assert "note" not in job_status(c, jid)

