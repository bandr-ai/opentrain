"""Which charts a training job shows: recommended by method and warnings, chosen by the agent."""

from types import SimpleNamespace

import pytest

from opentrain.kernel import charts
from opentrain.kernel.jobs import JobContext, Jobs
from opentrain.kernel.project import Project
from opentrain.kernel.tool import ToolError
from opentrain.kernel.tools.command import _Progress
from opentrain.kernel.tools.train import job_charts, job_status


def _rl(signal: float) -> dict:
    xs = [i / 9 for i in range(10)]
    return {"method": "rl", "curve": [[x, 0.0] for x in xs], "reward_curve": [[x, 0.3] for x in xs],
            "series": {"signal": [[x, signal] for x in xs], "kl": [[x, 0.01] for x in xs]}}


def test_rl_leads_with_reward_and_a_stuck_run_adds_the_signal_chart_with_why():
    assert charts.recommend(_rl(0.6))["live"] == ["reward"]
    rec = charts.recommend(_rl(0.02))
    assert rec["live"] == ["reward", "signal"]
    assert "2%" in rec["warnings"][0]["why"] and rec["warnings"][0]["chart"] == "signal"
    assert rec["metrics"][:3] == ["reward", "signal", "kl"]


def test_sft_warns_when_validation_loss_turns_back_up():
    job = {"method": "sft", "curve": [[i / 9, 2 - i * 0.2] for i in range(10)],
           "series": {"val_loss": [[0.1, 2.0], [0.3, 1.5], [0.5, 1.4], [0.7, 1.5], [0.9, 1.7]]}}
    rec = charts.recommend(job)
    assert rec["live"] == ["loss"] and rec["warnings"][0]["chart"] == "loss"
    assert "val_loss" not in rec["metrics"]  # drawn on the loss chart


@pytest.fixture
def ctx(tmp_path):
    p = Project(tmp_path)
    p.services["jobs"] = Jobs(p)
    sid = p.store.create("session", {"title": "t"})["id"]
    job = p.store.create("job", {"session_id": sid, "kind": "train", "title": "rl", "state": "succeeded", **_rl(0.02)})
    return SimpleNamespace(project=p, session_id=sid), job["id"]


def test_the_agent_sees_every_series_and_chooses_what_shows(ctx):
    c, jid = ctx
    seen = job_status(c, jid)["charts"]
    assert seen["series"]["signal"]["latest"] == 0.02 and seen["shown"]["chosen_by"] == "recommendation"
    job_charts(c, jid, live=["signal", "kl"], why={"kl": "grader may be gamed"})
    shown = c.project.store.get("job", jid)["charts"]
    assert shown["live"] == ["signal", "kl"] and shown["by"] == "agent" and shown["why"] == {"kl": "grader may be gamed"}
    assert job_status(c, jid)["charts"]["shown"]["chosen_by"] == "agent"
    with pytest.raises(ToolError, match="not reported"):
        job_charts(c, jid, live=["perplexity"])
    with pytest.raises(ToolError, match="1 to 3"):
        job_charts(c, jid, live=["reward", "signal", "kl", "loss"])


def test_a_scripts_own_numbers_become_series(ctx):
    c, jid = ctx
    jc = JobContext(c.project.services["jobs"], jid)
    prog = _Progress(jc, c.project.directory, None, None, None)
    prog.line("epoch 1 OPENTRAIN_METRIC wer=0.21 mos=3.9")
    prog.line("OPENTRAIN_METRIC wer=0.18")
    series = c.project.store.get("job", jid)["series"]
    assert [p[1] for p in series["wer"]] == [0.21, 0.18] and [p[1] for p in series["mos"]] == [3.9]
