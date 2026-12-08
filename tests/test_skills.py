"""Every playbook and agent prompt agrees with the code: the tools, commands and skills it names exist."""

from __future__ import annotations

import inspect
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = sorted(ROOT.glob("skills/*/SKILL.md")) + sorted((ROOT / "src/opentrain/agents").glob("*.md"))

# backticked snake_case words that are not tools or tool parameters: outcomes, page fields, recipe keys
VOCAB = {"failing_check", "tool_errors", "model_error", "out_of_tokens", "mean_tokens", "ready_on",
         "if_it_does_not_beat_the_baseline", "left_label", "right_label", "x_label", "y_label", "lora_target",
         "research_ideas", "drop_tool_loops", "max_containers", "restart_needed"} | set(__import__("opentrain.kernel.plugs", fromlist=["RECIPE_OPTIONS"]).RECIPE_OPTIONS)


def _tools():
    from opentrain.kernel.tools import artifacts, coding, data, general, ops, research, train

    return [t for m in (general, ops, data, train, coding, artifacts, research) for t in m.tools()]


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
    known = {t.name for t in tools} | _params(tools) | set(plan.KINDS) | VOCAB
    bad = {}
    for f in DOCS:
        for tok in re.findall(r"`([a-z][a-z0-9]*_[a-z0-9_]+)", f.read_text()):
            if tok not in known:
                bad.setdefault(str(f.relative_to(ROOT)), set()).add(tok)
    assert not bad, bad


def test_every_opentrain_command_in_a_playbook_exists():
    from opentrain.app.commands.top import parser

    top = next(a for a in parser()._actions if a.__class__.__name__ == "_SubParsersAction").choices
    bad = []
    for f in DOCS + [ROOT / "README.md"]:
        for cmd in re.findall(r"`opentrain ([a-z][a-z-]*)", f.read_text()):
            if cmd not in top:
                bad.append((f.name if f.name != "SKILL.md" else f.parent.name, cmd))
    assert not bad, bad


def test_every_skill_a_prompt_routes_to_exists():
    from opentrain.kernel.skills import Skills

    names = set(Skills().all())
    bad = []
    for f in DOCS + [ROOT / "src/opentrain/kernel/tools/general.py", ROOT / "src/opentrain/kernel/bridge.py"]:
        for fam, verb in re.findall(r"(?<![\w./])(goal|data|train|eval|artifact|research)/([a-z-]+)\b(?![./])", f.read_text()):
            if f"{fam}/{verb}" not in names:
                bad.append((f.name, f"{fam}/{verb}"))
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
    assert "teacher frontier" not in body and "Never run Claude or Codex on the tasks" in body


def test_the_main_agent_starts_small_and_a_skill_brings_its_tools():
    from opentrain.kernel.skills import Skills
    from opentrain.kernel.tool import Registry
    from opentrain.kernel.tools import CORE, PACKS

    reg = Registry()
    reg.add(*_tools())

    class Agent:
        name = "train"

    start = {t.name for t in reg.for_agent(Agent(), None, set())}
    assert start == set(CORE) and "tasks_mine" not in start and "dataset_import" not in start
    coding = Skills().get("goal/coding")
    assert set(coding.tools) == {"coding", "train", "data"}
    after = {t.name for t in reg.for_agent(Agent(), None, set(coding.tools))}
    assert {"tasks_mine", "tasks_generate", "sample_run", "eval_request", "data_build"} <= after
    assert "dataset_eval" in after  # the personal-eval tracks are datasets: goal/coding scores them with it
    assert len({t.name for t in reg.for_agent(Agent(), None, None)}) == len(_tools())  # no packs: everything
    for name, sk in Skills().all().items():
        assert set(sk.tools) <= set(PACKS), (name, sk.tools)


def test_sketch_style_is_shared_context_and_honors_project_override(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from opentrain.kernel.context import artifact_style, system_prompt

    monkeypatch.setattr('opentrain.kernel.context.environment', lambda _: 'test environment')
    project = SimpleNamespace(directory=tmp_path)
    agent = SimpleNamespace(name='train', prompt='Help with training')
    text = system_prompt(project, agent)
    assert '# Shared artifact style (excalidraw-diagram)' in text
    assert 'native sketch renderer' in text
    assert 'An overview is not spending approval' in text
    # Personal style overrides apply to both first and resumed provider turns.
    folder = tmp_path / '.opentrain/skills/excalidraw-diagram'
    folder.mkdir(parents=True)
    (folder / 'SKILL.md').write_text('---\nname: excalidraw-diagram\n---\nUse my project sketch preference.')
    assert 'Use my project sketch preference.' in artifact_style(project, agent)
    assert 'Use my project sketch preference.' in system_prompt(project, agent)
    assert artifact_style(project, SimpleNamespace(name='data')) == ''


def test_a_loaded_skill_can_call_every_tool_it_names():
    """A playbook that names a tool its own ``tools:`` packs never bring sends the agent to a tool it cannot see
    (goal/coding named dataset_eval, train/post-train dataset_train, both in the data pack it did not load)."""
    from opentrain.kernel.skills import Skills
    from opentrain.kernel.tools import CORE, PACKS

    names = {t.name for t in _tools()}
    for sk in Skills(ROOT).all().values():
        visible = set(CORE).union(*(PACKS.get(p, set()) for p in sk.tools))
        named = {w for w in re.findall(r"`([a-z]+_[a-z_]+)[`( ]", sk.body) if w in names}
        missing = sorted(named - visible)
        assert not missing, f"{sk.name} names {missing} but its tools: line does not bring them"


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
    assert s.description == "Two lines folded." and s.tools == ("data", "train")
    assert any("broken" in path for path in sk.broken())
    assert "unreadable skill" in sk.index()
    assert sk.get("post-train").name == "train/post-train"  # a skill is found by its folder name too
