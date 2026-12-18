"""What the model reads about each verb: one whole line per action, and `help` for the rest."""

from __future__ import annotations

import asyncio
import re
from types import SimpleNamespace

import pytest


def _reg():
    from opentrain.kernel.tool import Registry
    from opentrain.kernel.tools import add_all

    return add_all(Registry())


def _lines(reg):
    from opentrain import ot

    for verb in ot.VERBS:
        for line in reg.tools[verb].description.split("\n"):
            if line.startswith("- "):
                action, rest = line[2:].split(": ", 1)
                yield verb, action, rest.rsplit(". Args: ", 1)[0]


def test_every_action_line_is_a_whole_sentence_that_says_what_it_does():
    """build_verb once kept text up to the first `:` `;` or `.`: 14 actions read just "Job", others stopped
    mid-parenthesis ("(prompt, sft, rejection, opd, rl"), and the rules after it never reached the model."""
    from opentrain import ot

    seen = list(_lines(_reg()))
    assert len(seen) >= sum(len(a) for _, a in ot.VERBS.values())
    for verb, action, said in seen:
        assert len(said.split()) >= 3, (verb, action, said)
        assert not re.fullmatch(r"(a )?job", said, re.I), (verb, action, said)
        for o, c in ("()", "[]", "{}"):
            assert said.count(o) == said.count(c), f"{verb} {action} is cut mid-bracket: {said}"
        assert len(said) <= ot.SUMMARY_MAX, f"{verb} {action}: write a shorter first sentence ({len(said)})"
        assert not said.endswith((",", ":", ";", " (")), (verb, action, said)


def test_summary_takes_the_first_whole_sentence():
    from opentrain.ot import summary

    assert summary("Job: run a model (v3, e.g. a version. Or not) on rows. More here.") == \
        "Job: run a model (v3, e.g. a version. Or not) on rows"
    assert summary("Restart it, e.g. after an edit. Then wait.") == "Restart it, e.g. after an edit"


def test_an_argument_two_actions_share_accepts_what_each_of_them_accepts():
    """`recipe` showed `recipe defaults`' five methods for `method` on `recipe framework` too, so a DPO framework
    could not be asked for; `kind` showed the model kinds to `recipe file`; `asked_for` lost its type."""
    from opentrain import ot
    from opentrain.kernel.tool import validate

    reg = _reg()
    for verb in ot.VERBS:
        t = reg.tools.get(verb)
        for action, inner in (t.actions or {}).items() if t else ():
            for k, v in (inner.schema.get("properties") or {}).items():
                merged = t.schema["properties"][k]
                if "enum" in merged:
                    assert merged["enum"] == v.get("enum"), f"{verb} {k}: {action} does not take {merged['enum']}"
                if "type" in merged:
                    own = v.get("type")
                    assert own is not None, f"{verb} {k}: {action} takes any type"
                    kinds = merged["type"] if isinstance(merged["type"], list) else [merged["type"]]
                    assert set(own if isinstance(own, list) else [own]) <= set(kinds), (verb, k, action)
    recipe = reg.tools["recipe"].schema["properties"]
    assert 'defaults: one of "prompt", "sft"' in recipe["method"]["description"]
    assert "framework:" in recipe["method"]["description"] and "file:" in recipe["kind"]["description"]
    assert set(recipe["asked_for"]["type"]) == {"array", "object"}
    validate(reg.tools["recipe"], {"action": "framework", "method": "dpo"})
    validate(reg.tools["recipe"], {"action": "file", "kind": "coding", "asked_for": {"what": "x", "main": True}})


def test_help_gives_each_actions_full_description_and_rules():
    from opentrain import ot

    reg = _reg()
    ev = reg.tools["eval"]
    assert "help" in ev.actions and "help" in ev.schema["properties"]["action"]["enum"]
    out = ot.explain("eval", ev.actions, "dataset")
    assert "at most 3 held-out evals" in out and "batched=false" in out and "## eval dataset" in out
    full = asyncio.run(ev.actions["help"].execute(None))
    assert "## eval doctor" in full and "## eval help" not in full
    run = ot.explain("run", reg.tools["run"].actions, "dataset")
    assert "pre-flight" in run and "dataset_train" not in run  # spoken in verbs
    from opentrain.kernel.tool import ToolError

    with pytest.raises(ToolError, match="not one of its actions"):
        ot.explain("eval", ev.actions, "nope")


def test_help_and_the_verb_show_only_what_the_agent_may_call(tmp_path):
    from opentrain import ot
    from opentrain.kernel.agent import load
    from opentrain.kernel.permission import Permissions

    reg = _reg()
    agents, _ = load(None)
    perms = Permissions(SimpleNamespace(directory=tmp_path, store=SimpleNamespace(find=lambda *_: [])))
    recipe = agents["recipe"]  # the recipe agent may search and read, never turn web search on or off
    v = ot.view(reg.tools["research"], recipe, perms)
    assert v is not None and "help" in v.actions and "search" in v.actions and "engine" not in v.actions
    ctx = SimpleNamespace(project=SimpleNamespace(services={"permissions": perms}), agent=recipe)
    out = asyncio.run(v.actions["help"].execute(ctx))
    assert "## research search" in out and "## research engine" not in out
    jobs = ot.view(reg.tools["jobs"], agents["train"], perms)  # the train agent is denied job_wait
    assert "wait" not in jobs.actions and "wait" not in jobs.description


def test_rows_and_logs_reach_the_model_word_for_word(live):
    """Results were spoken in verbs wholesale, so a dataset row that said `job_status` or plan_set reached the
    model rewritten. Operations that return someone else's words are passed through as they are."""
    from opentrain.kernel.engines.scripted import ScriptedProvider

    row = {"prompt": "Call job_status, then `export`.", "completion": "plan_set done"}
    prov = ScriptedProvider.register("rows", [
        [{"tool": "data", "input": {"action": "add", "name": "words", "rows": [row]}}],
        [{"tool": "data", "input": {"action": "show", "name": "words"}}], ["ok"]])
    c = live.client(live.proj)
    s = c.post("/api/session", {"model": "scripted/rows"})
    c.post(f"/api/session/{s['id']}/prompt", {"text": "go"})
    c.post(f"/api/session/{s['id']}/wait", {"timeout": 20})
    shown = [p["tool"] for m in c.get(f"/api/session/{s['id']}/message") for p in m["parts"]
             if p["type"] == "tool" and p["tool"]["name"] == "dataset_show"][0]
    out = shown.get("output") or shown.get("error")
    assert "Call job_status, then `export`." in out and "plan_set done" in out, out
    assert len(prov.requests) == 3


def test_fixed_notes_the_model_reads_name_calls_it_can_make():
    """The shell's leftover-process note said job_stop / job_command, and the MCP instructions named operations,
    where no speak() runs."""
    import inspect

    from opentrain import ot
    from opentrain.kernel import bridge
    from opentrain.kernel.tools import general

    internal = [n for n in ot.SAY if "_" in n and n not in {a for _, acts in ot.VERBS.values() for a in acts}]
    note = inspect.getsource(general).split("left processes running", 1)[1][:400]
    text = bridge.instructions()
    for name in internal:
        assert not re.search(rf"(?<![\w/.-]){name}(?![\w\"])", note), name
        assert not re.search(rf"(?<![\w/.-]){name}(?![\w\"])", text), name
