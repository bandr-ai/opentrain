"""The check subagent: built in, a subagent, read-only, and blind to sealed tasks: it reads the project's files
through read/glob/grep, whose path guard (``paths.guard``, ``paths.hidden``) keeps sealed files closed."""

from opentrain.kernel import agent, permission

WRITES = ("shell", "edit", "write", "webfetch", "job_start", "eval_request", "job_stop",
          "gpu_stop", "serving_start", "server_restart", "plan_set", "question", "subagent", "task_add")


def test_check_is_a_built_in_read_only_subagent():
    agents, problems = agent.load()
    assert not problems
    check = agents["check"]
    assert check.subagent and not check.primary
    for action in WRITES:  # no shell or writes, no spending, no jobs
        assert permission.evaluate(check.permissions, action, "*") == "deny", action
    for action in ("job_logs", "run_doctor", "evals", "attempt_show", "gpus", "read", "glob", "grep"):
        assert permission.evaluate(check.permissions, action, "*") == "allow", action
