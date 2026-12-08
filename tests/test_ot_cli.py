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
    assert cli.parse("eval", ["dataset", "--json", '{"rows": 50}', "name=s"]) == {"action": "dataset", "rows": 50,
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
