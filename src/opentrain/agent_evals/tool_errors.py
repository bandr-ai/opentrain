"""Which tool calls fail, and how: the evidence for fixing a tool's description.

Reads a project's chats (read-only) and groups every failed tool call by tool and by the kind of error,
with how often it happened and one example of the arguments sent. A group that is large and is about the
arguments (a missing or wrongly shaped field, an unknown key) points at a description to make clearer;
refusals that are working as meant (the budget, a dropped plan step) are labelled as such.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

KINDS: list[tuple[str, re.Pattern[str]]] = [
    ("arguments", re.compile(r"(?i)^(argument `|missing required argument|unknown argument|arguments must be|"
                             r"the arguments were not valid json)")),
    ("loop guard", re.compile(r"(?i)^(not run: this exact|not run: this turn is going round)")),
    ("set aside", re.compile(r"(?i)^(not run yet|set aside|not run: you wrote first)")),
    ("interrupted", re.compile(r"(?i)^interrupted")),
    ("refused by policy", re.compile(r"(?i)(budget|held[- ]out|sealed|plan is waiting|set this chat's plan|"
                                     r"dropped|not approved|gate)")),
    ("permission", re.compile(r"(?i)(permission|may not use|denied|rejected)")),
    ("not found", re.compile(r"(?i)(no such|not found|does not exist|unknown (tool|dataset|task|version))")),
    ("timeout", re.compile(r"(?i)(timed out|timeout)")),
    ("remote service", re.compile(r"(?i)(http(error)? ?[45]\d\d|\b[45]\d\d\b|connection|unreachable)")),
]
"""Error kinds, first match wins. "arguments" is the one a clearer description fixes."""


@dataclass
class Group:
    tool: str
    kind: str
    count: int = 0
    calls: int = 0  # every call of this tool, failed or not
    example_error: str = ""
    example_input: str = ""
    prefixes: Counter = field(default_factory=Counter)


def kind_of(error: str) -> str:
    for name, rx in KINDS:
        if rx.search(error or ""):
            return name
    return "other"


def _prefix(error: str) -> str:
    """The error's stable start: numbers and quoted values blanked, so the same failure groups together."""
    first = (error or "").strip().splitlines()[0] if (error or "").strip() else ""
    first = re.sub(r"`[^`]*`|\"[^\"]*\"|'[^']*'", "…", first)
    first = re.sub(r"\d+(\.\d+)?", "N", first)
    return first[:80]


def group(parts: list[dict[str, Any]]) -> list[Group]:
    """Failed tool parts grouped by (tool, kind), largest first."""
    groups: dict[tuple[str, str], Group] = {}
    calls: Counter = Counter()
    for p in parts:
        t = p.get("tool") or {}
        if p.get("type") != "tool" or not t.get("name"):
            continue
        calls[t["name"]] += 1
        if t.get("state") != "error":
            continue
        err = str(t.get("error") or "")
        k = kind_of(err)
        g = groups.setdefault((t["name"], k), Group(t["name"], k))
        g.count += 1
        g.prefixes[_prefix(err)] += 1
        if not g.example_error:
            g.example_error = err[:240]
            g.example_input = json.dumps(t.get("input"), default=str)[:240]
    out = sorted(groups.values(), key=lambda g: (-g.count, g.tool, g.kind))
    for g in out:
        g.calls = calls[g.tool]
    return out


def from_project(directory: Path) -> list[Group]:
    """Groups from every chat in a project, its store opened read-only."""
    from .decisions.cases import _ReadOnlyStore

    store = _ReadOnlyStore(Path(directory) / ".opentrain" / "opentrain.db")
    try:
        return group(store.find("part"))
    finally:
        store.close()


def report(groups: list[Group], top: int = 20) -> str:
    """The groups as plain text: what fails most, how, and one example of each."""
    if not groups:
        return "No failed tool calls."
    total = sum(g.count for g in groups)
    lines = [f"{total} failed tool call(s) in {len(groups)} group(s); 'arguments' ones point at a description to fix."]
    for g in groups[:top]:
        share = f" of {g.calls} calls ({100 * g.count / g.calls:.0f}%)" if g.calls else ""
        lines.append(f"\n{g.count}{share}  {g.tool}  [{g.kind}]")
        for prefix, n in g.prefixes.most_common(3):
            lines.append(f"    {n}x {prefix}")
        lines.append(f"    e.g. input {g.example_input}")
        lines.append(f"         error {g.example_error}")
    if len(groups) > top:
        lines.append(f"\n... and {len(groups) - top} smaller group(s)")
    return "\n".join(lines)
