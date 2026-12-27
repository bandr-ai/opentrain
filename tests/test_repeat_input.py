"""A job's input for the repeat guard is the whole tool call and the files it names, for every tool: search-picks,
round 7 (19:46:59, 19:47:11), dataset_eval was refused "its input has not changed" after the agent changed both
its command and pick.py, because that call site passed no fingerprint and the guard keyed on the title."""

from __future__ import annotations

import time

import pytest

from opentrain.kernel import plan
from opentrain.kernel.jobs import Jobs
from opentrain.kernel.project import Project
from opentrain.kernel.tool import ToolError


def _eval(jobs, sid, args):
    token = plan.CALL.set(plan.Call("dataset_eval", args))
    try:
        def work(ctx):
            raise RuntimeError("FrozenError: the predict command exited 1: KeyError: 'answer'")

        job = jobs.start_local(sid, "eval", "score picks-v2 on picks-heldout", work)
    finally:
        plan.CALL.reset(token)
    for _ in range(200):
        if jobs.get(job["id"])["state"] != "running":
            return job
        time.sleep(0.02)
    raise AssertionError("job did not end")


def test_a_changed_command_or_script_is_a_new_input_and_an_unchanged_one_is_held(tmp_path):
    project = Project(tmp_path, state=tmp_path / "state")
    sid = project.create_session(metadata={})["id"]
    jobs = Jobs(project, loop=None)
    (tmp_path / "pick.py").write_text("print('v1')\n")
    args = {"name": "picks-heldout", "label": "picks-v2", "command": "python pick.py --k 3"}
    _eval(jobs, sid, args)
    _eval(jobs, sid, args)
    with pytest.raises(ToolError, match="input has not changed"):
        _eval(jobs, sid, args)
    _eval(jobs, sid, {**args, "command": "python pick.py --k 5"})  # another command: it starts
    (tmp_path / "pick.py").write_text("print('v2')\n")
    _eval(jobs, sid, {**args, "command": "python pick.py --k 5"})  # the same command, pick.py edited: it starts
    with pytest.raises(ToolError, match="input has not changed"):
        _eval(jobs, sid, {**args, "command": "python pick.py --k 5"})


def test_a_reworded_view_is_the_same_input_and_stays_held(tmp_path):
    """Review of #289: `view` (the graphs the person watches) went into the input, so rewording a graph got a job
    that had failed the same way twice started again, and a broken paid job could keep rerunning."""
    project = Project(tmp_path, state=tmp_path / "state")
    sid = project.create_session(metadata={})["id"]
    jobs = Jobs(project, loop=None)
    (tmp_path / "train.py").write_text("print('v1')\n")
    args = {"title": "sft 4b", "command": "python train.py", "gpu": "H100",
            "view": [{"kind": "line", "x": "step", "y": ["loss"]}]}
    _eval(jobs, sid, args)
    _eval(jobs, sid, {**args, "view": [{"kind": "line", "x": "step", "y": ["loss"], "note": "watch the loss"}]})
    with pytest.raises(ToolError, match="input has not changed"):
        _eval(jobs, sid, {**args, "view": [{"kind": "bar", "x": "step", "y": ["grad_norm"]}]})
    _eval(jobs, sid, {**args, "command": "python train.py --lr 1e-5"})  # what runs changed: it starts


def test_a_reworded_view_on_a_ladders_custom_rung_is_the_same_input(tmp_path):
    project = Project(tmp_path, state=tmp_path / "state")
    sid = project.create_session(metadata={})["id"]
    jobs = Jobs(project, loop=None)
    custom = {"command": "python train.py", "view": [{"kind": "line", "x": "step", "y": ["loss"]}]}

    def ladder(custom):
        return {"dataset": "picks", "rungs": ["custom"], "settings": {"custom": custom}}

    _eval(jobs, sid, ladder(custom))
    _eval(jobs, sid, ladder({**custom, "view": [{"kind": "none", "note": "nothing to draw yet"}]}))
    with pytest.raises(ToolError, match="input has not changed"):
        _eval(jobs, sid, ladder({**custom, "view": None}))
