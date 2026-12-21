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
