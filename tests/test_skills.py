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
         "research_ideas", "also_runs"} | set(__import__("opentrain.plugs", fromlist=["RECIPE_OPTIONS"]).RECIPE_OPTIONS)


def _tools():
    from opentrain.core.tools import artifacts, coding, data, general, research, train

    return [t for m in (general, data, train, coding, artifacts, research) for t in m.tools()]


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
    from opentrain.core import plan

    tools = _tools()
    known = {t.name for t in tools} | _params(tools) | set(plan.KINDS) | VOCAB
    bad = {}
    for f in DOCS:
        for tok in re.findall(r"`([a-z][a-z0-9]*_[a-z0-9_]+)", f.read_text()):
            if tok not in known:
                bad.setdefault(str(f.relative_to(ROOT)), set()).add(tok)
    assert not bad, bad


def test_every_opentrain_command_in_a_playbook_exists():
    from opentrain.cli import build_parser
    from opentrain.commands.top import parser

    def subs(p):
        return next(a for a in p._actions if a.__class__.__name__ == "_SubParsersAction").choices

    top, dbg = subs(parser()), subs(build_parser())
    bad = []
    for f in DOCS:
        for cmd, sub in re.findall(r"`opentrain ([a-z][a-z-]*)(?: ([a-z][a-z-]*))?", f.read_text()):
            if cmd not in top:
                bad.append((f.name if f.name != "SKILL.md" else f.parent.name, cmd))
            elif cmd == "debug" and sub:
                if sub not in dbg:
                    bad.append((f.parent.name, f"debug {sub}"))
    assert not bad, bad


def test_every_skill_a_prompt_routes_to_exists():
    from opentrain.core.skills import Skills

    names = set(Skills().all())
    bad = []
    for f in DOCS + [ROOT / "src/opentrain/core/tools/general.py", ROOT / "src/opentrain/core/bridge.py"]:
        for fam, verb in re.findall(r"(?<![\w./])(goal|data|train|eval|cl|bandits|artifact|research)/([a-z-]+)\b(?![./])", f.read_text()):
            if f"{fam}/{verb}" not in names:
                bad.append((f.name, f"{fam}/{verb}"))
    assert not bad, bad


def test_the_coding_playbook_never_runs_claude_by_default():
    from opentrain.core.tools.train import sample_run
    from opentrain.service import RunService

    assert inspect.signature(sample_run).parameters["teacher"].default == "base"
    assert inspect.signature(RunService.t_sample_run).parameters["teacher"].default == "base"
    body = (ROOT / "skills/goal-coding/SKILL.md").read_text()
    assert "teacher frontier" not in body and "Never run Claude or Codex on the tasks" in body
