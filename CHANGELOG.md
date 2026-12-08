# Changelog

All notable changes to opentrain-cli. Versions follow [semantic versioning](https://semver.org); before
1.0 a minor version may change the command line, the Trainfile or the project's state format, and
says so here.

## [Unreleased]

### Fixes from the bench rerun and an audit of the package
- `eval`'s tool schema listed `eval personal`'s own sub-steps (show, focus, add, build) as its actions, so a
  model that follows the schema strictly could not make one valid eval call: every open-weight bench run on
  2026-12-08 failed this way. Each verb's schema now lists exactly its own actions; `eval personal` takes
  `step` for its sub-step (it never reached the tool before).
- A verb call with an action the verb does not have (`eval show`, `eval build`) now counts toward stopping a
  turn that repeats it: those calls failed before the loop guard saw them, and open-weight models repeated
  one 448 to 707 times per run until the spend cap. The error names the verb that has that action, or the
  action whose arguments fit, with its arguments.
- `opentrain gpus --stop` (stop everything that bills) works again: the agent's `gpus` verb had taken it.
  Every command a person types stays theirs unless a verb action follows.
- The `monitor` subagent is gone: job warnings now wake the agent and the per-turn line shows running jobs,
  and it let an agent poll jobs past the loop guard. The `data` subagent may now generate, prove and repair
  tasks, as its playbook tells it to.
- The `skill` tool no longer claims that loading a skill brings tools (the tool list is fixed).
- `docs/REFERENCE.md` lists the agents and slash commands that exist.
