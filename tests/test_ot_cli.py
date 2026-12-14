"""`ot <verb> [action] key=value`: the verbs from a shell, for agents without MCP."""

from __future__ import annotations

import pytest

from opentrain.app.commands.top import VERBS as HUMAN
from opentrain.ot import cli


def test_a_verb_call_is_told_apart_from_a_human_command():
    assert cli.wants(["data", "search", "query=x"], HUMAN)
    assert cli.wants(["run", "dataset", "name=x"], HUMAN)  # an action follows: the verb
    assert not cli.wants(["run", "fix the failing test"], HUMAN)  # the human `ot run "<instruction>"`
    assert not cli.wants(["traces"], HUMAN) and not cli.wants(["serve"], HUMAN)


def test_values_parse_as_json_when_they_can():
    assert cli.parse("data", ["search", "query=python review", "limit=5", "public=true", 'tags=["a"]']) == {
        "action": "search", "query": "python review", "limit": 5, "public": True, "tags": ["a"]}
    assert cli.parse("jobs", []) == {}  # the default action
    assert cli.parse("eval", ["dataset", "--json", '{"limit": 50}', "name=s"]) == {"action": "dataset", "limit": 50,
                                                                                  "name": "s"}
    with pytest.raises(ValueError, match="needs an action: search"):
        cli.parse("data", ["query=x"])


def test_help_names_every_verb_and_a_verbs_arguments(capsys):
    assert cli.main(["help"]) == 0
    out = capsys.readouterr().out
    assert all(f"  {v} " in out for v in cli.VERBS)
    assert cli.main(["help", "jobs"]) == 0
    out = capsys.readouterr().out
    assert "- logs:" in out and "job_id" in out


def test_help_has_every_action_the_server_has():
    """`ot help run` once came from a hand-kept list of tool modules without the ladder's, so it left out
    `run ladder`. Help reads the server's own registry: every action of every verb is in it, in full."""
    from opentrain.ot import VERBS

    for verb, (_, actions) in VERBS.items():
        out = cli.help_text(verb)
        for action in actions:
            assert f"- {action}:" in out and f"## {verb} {action}\n" in out, (verb, action)
            assert cli.help_text(verb, action).startswith(f"## {verb} {action}\n")


def test_the_examples_in_the_docstring_are_calls_the_server_accepts():
    """The docstring showed `--json '{"rows": 50}'`, which `eval dataset` refuses (it takes `limit`)."""
    import shlex

    from opentrain import ot
    from opentrain.kernel.tool import Registry
    from opentrain.kernel.tools import add_all

    reg = add_all(Registry())
    calls = [shlex.split(line.strip())[1:] for line in cli.__doc__.splitlines() if line.strip().startswith("ot ")
             and not line.strip().startswith("ot help") and "<" not in line]
    assert len(calls) >= 3
    for argv in calls:
        args = cli.parse(argv[0], argv[1:])
        ot.resolve(argv[0], args, reg.tools[argv[0]].actions)  # raises when an argument is not the action's


def test_every_command_a_person_types_stays_theirs():
    """`opentrain gpus --stop` (stop everything that bills, in the docs and in billing errors) was taken by the
    agent's `gpus` verb: every subcommand of the human CLI is listed, so a verb only wins when an action follows."""
    from opentrain.app.commands import top
    from opentrain.ot import VERBS
    from opentrain.ot import cli as ot_cli

    subs = next(a for a in top.parser()._actions if a.__class__.__name__ == "_SubParsersAction").choices
    assert set(subs) <= set(top.VERBS), sorted(set(subs) - set(top.VERBS))
    assert not ot_cli.wants(["gpus", "--stop"], top.VERBS) and not ot_cli.wants(["gpus"], top.VERBS)
    assert ot_cli.wants(["gpus", "stop", "id=x"], top.VERBS) and "gpus" in VERBS
