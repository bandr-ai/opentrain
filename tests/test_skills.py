"""Every playbook and agent prompt agrees with the code: the tools, commands and skills it names exist."""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = sorted(ROOT.glob("skills/*/SKILL.md")) + sorted((ROOT / "src/opentrain/agents").glob("*.md"))


def _texts(paths):
    """(name, text) for each doc, and the train agent's built prompt (kernel/prompt.py)."""
    from opentrain.kernel import prompt

    return [(p.name if p.name != "SKILL.md" else p.parent.name, p.read_text()) for p in paths] + [
        ("kernel/prompt.py", prompt.DEFAULT)]

# backticked snake_case words that are not tools or tool parameters: outcomes, page fields, recipe keys
VOCAB = {"failing_check", "tool_errors", "model_error", "out_of_tokens", "mean_tokens", "ready_on",
         "if_it_does_not_beat_the_baseline", "left_label", "right_label", "x_label", "y_label", "lora_target",
         "research_ideas", "drop_tool_loops", "max_containers", "restart_needed", "data_explain"} | set(__import__("opentrain.kernel.plugs", fromlist=["RECIPE_OPTIONS"]).RECIPE_OPTIONS)


def _tools():
    from opentrain.kernel.tools import (
        artifacts,
        coding,
        compare,
        data,
        framework_design,
        general,
        ladder,
        ops,
        recipe_design,
        recipe_run,
        research,
        review,
        train,
    )

    return [t for m in (general, ops, data, ladder, compare, train, coding, artifacts, research, recipe_design,
                        framework_design, review, recipe_run) for t in m.tools()]


def _params(tools) -> set[str]:
    out: set[str] = set()

    def walk(s):
        if isinstance(s, dict):
            out.update((s.get("properties") or {}).keys())
            for v in s.values():
                walk(v)
        elif isinstance(s, list):
            for v in s:
                walk(v)

    for t in tools:
        walk(t.schema)
    return out


def test_every_backticked_tool_name_in_a_playbook_is_a_real_tool_or_parameter():
    from opentrain.kernel import plan

    tools = _tools()
    from opentrain.kernel import settings

    known = {t.name for t in tools} | _params(tools) | set(plan.KINDS) | set(plan.STEP_FIELDS) | set(settings.KNOWN) | VOCAB
    bad = {}
    for name, text in _texts(DOCS):
        for tok in re.findall(r"`([a-z][a-z0-9]*_[a-z0-9_]+)", text):
            if tok not in known:
                bad.setdefault(name, set()).add(tok)
    assert not bad, bad


def test_every_opentrain_command_in_a_playbook_exists():
    from opentrain.app.commands.top import parser

    top = next(a for a in parser()._actions if a.__class__.__name__ == "_SubParsersAction").choices
    bad = []
    for name, text in _texts(DOCS + [ROOT / "README.md"]):
        for cmd in re.findall(r"`opentrain ([a-z][a-z-]*)", text):
            if cmd not in top:
                bad.append((name, cmd))
    assert not bad, bad


def test_every_skill_a_prompt_routes_to_exists():
    from opentrain.kernel.skills import Skills

    names = set(Skills().all())
    bad = []
    for name, text in _texts(DOCS + [ROOT / "src/opentrain/kernel/tools/general.py",
                                     ROOT / "src/opentrain/kernel/bridge.py"]):
        for fam, verb in re.findall(r"(?<![\w./])(goal|data|train|eval|artifact|research)/([a-z-]+)\b(?![./])", text):
            if f"{fam}/{verb}" not in names:
                bad.append((name, f"{fam}/{verb}"))
    assert not bad, bad


def test_every_reference_file_a_skill_names_exists_beside_it():
    bad = []
    for f in sorted(ROOT.glob("skills/*/SKILL.md")):
        for ref in re.findall(r"references/([a-z0-9-]+\.md)", f.read_text()):
            beside, method = f.parent / "references" / ref, ROOT / "skills/post-train/references" / ref
            if not beside.is_file() and not ("train/post-train" in f.read_text() and method.is_file()):
                bad.append((f.parent.name, ref))
        for ref in sorted((f.parent / "references").glob("*.md")):
            assert f"references/{ref.name}" in f.read_text(), (f.parent.name, ref.name, "never pointed to")
    assert not bad, bad
    assert (ROOT / "skills/post-train/references/recipes.md").is_file()


def test_the_coding_playbook_never_runs_claude_by_default():
    from opentrain.kernel.tools.train import sample_run
    from opentrain.recipes.service import RunService

    assert inspect.signature(sample_run).parameters["teacher"].default == "base"
    assert inspect.signature(RunService.t_sample_run).parameters["teacher"].default == "base"
    body = (ROOT / "skills/goal-coding/SKILL.md").read_text()
    assert "teacher frontier" not in body and "Never run Claude or Codex on the tasks** unless the person asked for that in their own words" in body


def test_the_tool_list_is_fixed_and_every_operation_has_a_verb():
    """The main agent sees the same short list on every turn (the prompt cache holds, nothing a playbook names
    is hidden); each of OpenTrain's operations is one action of one verb."""
    from opentrain import ot
    from opentrain.kernel.tool import Registry

    reg = Registry()
    reg.add(*_tools())
    ot.register(reg)

    class Agent:
        name = "train"

    seen = {t.name for t in reg.for_agent(Agent(), None)}
    assert seen == {t.name for t in reg.for_agent(Agent(), None, {"coding", "data"})}  # packs change nothing
    assert set(ot.VERBS) <= seen and len(seen) <= 26, seen
    assert not seen & ot.INTERNAL
    ops = {t.name for t in _tools()} - {"shell", "read", "write", "edit", "glob", "grep", "todo", "skill", "subagent",
                                         "webfetch"}
    reached = {name for _, acts in ot.VERBS.values() for name in acts.values()}
    assert ops <= reached, sorted(ops - reached)


def test_a_verb_call_that_mixes_up_actions_says_how_to_fix_itself():
    from opentrain import ot
    from opentrain.kernel.tool import Registry, ToolError

    reg = Registry()
    reg.add(*_tools())
    ot.register(reg)
    jobs = reg.tools["jobs"]
    assert ot.resolve("jobs", {}, jobs.actions) == ("jobs", {})  # the default action
    assert ot.resolve("jobs", {"action": "logs", "job_id": "j1"}, jobs.actions)[0] == "job_logs"
    with pytest.raises(ToolError, match="not one of its actions: list, status, logs"):
        ot.resolve("jobs", {"action": "tail"}, jobs.actions)
    with pytest.raises(ToolError, match="jobs list does not take job_id"):
        ot.resolve("jobs", {"action": "list", "job_id": "j1"}, jobs.actions)
    ev = reg.tools["eval"]  # a made-up action is pointed at the one its arguments fit, with its arguments
    with pytest.raises(ToolError, match=r'Closest: \{"action": "dataset", \.\.\.\} with .*name\*'):
        ot.resolve("eval", {"action": "show", "name": "d", "model": "m"}, ev.actions)
    with pytest.raises(ToolError, match="`build` is an action of run: call that verb with action build"):
        ot.resolve("eval", {"action": "build", "about": "x"}, ev.actions)
    with pytest.raises(ToolError, match=r'Closest: \{"action": "results"'):
        ot.resolve("eval", {"action": "resuls"}, ev.actions)


def test_a_verb_call_that_cannot_resolve_still_counts_toward_stopping_the_turn():
    """On 2026-12-08 a model sent the same unknown action 707 times: resolution errors bypassed the guard."""
    from opentrain.kernel.loop_guard import LoopGuard

    guard, stopped = LoopGuard(), 0
    for _ in range(10):
        if guard.refusal("eval", {"action": "show"}):
            stopped += 1
            continue
        guard.record("eval", {"action": "show"}, "eval: `show` is not one of its actions", failed=True)
    assert guard.stop and stopped


def test_no_sketch_style_is_bundled_and_a_project_can_still_bring_its_own_page_skill(tmp_path, monkeypatch):
    """The hand-drawn page style is gone: no bundled skill, nothing in the prompt sends the agent to one. A project
    that wants its own page style can still add a skill, and it loads."""
    from types import SimpleNamespace

    from opentrain.kernel import prompt
    from opentrain.kernel.context import system_prompt
    from opentrain.kernel.skills import Skills

    monkeypatch.setattr('opentrain.kernel.context.environment', lambda _: 'test environment')
    project = SimpleNamespace(directory=tmp_path)
    text = system_prompt(project, SimpleNamespace(name='train', prompt='Help with training'))
    assert 'excalidraw' not in text.lower() and 'excalidraw' not in prompt.DEFAULT.lower()
    assert not any('excalidraw' in name for name in Skills(tmp_path).all())
    folder = tmp_path / '.opentrain/skills/page-style'
    folder.mkdir(parents=True)
    (folder / 'SKILL.md').write_text('---\nname: page-style\n---\nUse my project page preference.')
    assert 'Use my project page preference.' in Skills(tmp_path).get('page-style').body


def test_every_playbook_names_calls_the_agent_can_make():
    """Skills, agent prompts and slash commands speak in verbs: each `verb action` they name exists, and no
    operation's internal name is left for the agent to call."""
    from opentrain import ot
    from opentrain.kernel.skills import Skills

    reg_names = {t.name for t in _tools()}
    texts = {sk.name: sk.body for sk in Skills(ROOT).all().values()}
    for f in [*(ROOT / "src/opentrain/agents").glob("*.md"), *(ROOT / "src/opentrain/slash").glob("*.md")]:
        texts[f.name] = f.read_text().split("\n---", 1)[-1]
    from opentrain.kernel import prompt

    texts["kernel/prompt.py"] = prompt.DEFAULT
    for name, body in texts.items():
        left = {w for w in re.findall(r"`([a-z]+_[a-z_]+)[`( ]", body) if w in reg_names and w in ot.SAY}
        assert not left, f"{name} still names {sorted(left)}"
        for verb, action in re.findall(r"`([a-z]+) ([a-z_]+)`", body):
            if verb in ot.VERBS:
                assert action in ot.VERBS[verb][1], f"{name} names `{verb} {action}`"


def test_skill_front_matter_reads_the_agent_skills_format(tmp_path):
    """Folded descriptions and list-valued fields load; a file that cannot be read is reported, not dropped."""
    from opentrain.kernel.skills import Skills

    d = tmp_path / ".opentrain" / "skills"
    (d / "fold-me").mkdir(parents=True)
    (d / "fold-me" / "SKILL.md").write_text("---\nname: fold-me\ndescription: >\n  Two lines\n  folded.\n"
                                            "tools: [data, train]\n---\nBody.\n")
    (d / "broken").mkdir()
    (d / "broken" / "SKILL.md").write_text("---\nname broken\n---\nBody.\n")
    sk = Skills(tmp_path)
    s = sk.get("fold-me")
    assert s.description == "Two lines folded."
    assert any("broken" in path for path in sk.broken())
    assert "unreadable skill" in sk.index()
    assert sk.get("post-train").name == "train/post-train"  # a skill is found by its folder name too


def test_every_verb_schema_lists_exactly_its_own_actions():
    """`eval`'s schema once listed `personal`'s own sub-steps (show, focus, add, build) as its actions: models
    that follow the schema strictly could not make one valid eval call (2026-12-08)."""
    from opentrain import ot
    from opentrain.kernel.tool import Registry

    reg = Registry()
    reg.add(*_tools())
    ot.register(reg)
    for verb, (_, actions) in ot.VERBS.items():
        if verb in reg.tools:
            assert reg.tools[verb].schema["properties"]["action"]["enum"] == [*actions, ot.HELP], verb


def test_an_argument_two_actions_share_says_what_it_means_for_each():
    """`status goal` takes a required `goal`; its schema once carried `init`'s "leave it out" for it alone, and
    `eval version`'s required `version` read as `doctor`'s optional one (2026-12-10 audit)."""
    from opentrain import ot
    from opentrain.kernel.tool import Registry

    reg = Registry()
    reg.add(*_tools())
    ot.register(reg)
    goal = reg.tools["status"].schema["properties"]["goal"]["description"]
    assert goal.startswith("init: ") and "goal*" in goal and "goal_set" not in goal
    version = reg.tools["eval"].schema["properties"]["version"]["description"]
    assert "doctor: " in version and "version*" in version
    assert "train" in reg.tools["run"].schema["properties"]["smoke"]["description"]
    repo = reg.tools["tasks"].schema["properties"]["repo"]["description"]
    assert "repo_env*" in repo and "tasks repo_env" not in repo  # an action's name is not spoken as a call


def test_an_operation_with_its_own_sub_steps_reaches_them_through_its_verb():
    from opentrain import ot
    from opentrain.kernel.tool import Registry

    reg = Registry()
    reg.add(*_tools())
    ot.register(reg)
    ev = reg.tools["eval"]
    assert ot.resolve("eval", {"action": "personal", "step": "build"}, ev.actions) == ("personal_eval", {"step": "build"})
