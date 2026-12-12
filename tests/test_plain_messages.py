"""What a model or a person reads stays plain: no incident history, no internal references, no doubled words.

Scanned: the train agent's prompt, the agent and slash-command prompts, every skill and its references, every
tool's and verb's description and argument descriptions, upper-case string constants in the package (the
messages, reminders and notes), and the literal text of every exception raised with a message. Code comments
and docstrings are not scanned: they may keep dates and history.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "src" / "opentrain"

BANNED = {
    "an incident date": re.compile(r"(?<!read )(?<!as of )(?<!re-read )\b20\d\d-\d\d-\d\d\b"),
    "the bench": re.compile(r"(?<![\w-])bench\b", re.I),
    "what agents did": re.compile(r"\bagents (spent|did|kept|wasted|read|tried)\b", re.I),
    "a PR or issue number": re.compile(r"(?<![\w&#/])#\d{1,5}\b(?![\w-])"),
    "a doubled word": re.compile(r"\b([A-Za-z]{2,})\s+\1\b(?![.(])", re.I),  # not code: sys\nsys.path
    "scolding": re.compile(r"you will make mistakes|mistakes you will make|do not be lazy|don't be lazy|"
                           r"\bIMPORTANT:|\bCRITICAL:", re.I),
    # three or more capitalised words that are not a label ("PROXY GAIN:" names a failure mode; "COLD START
    # IS NOT A HANG" shouts)
    "shouting": re.compile(r"\b[A-Z][A-Z'-]*+(?: [A-Z][A-Z'-]*+){2,}+(?![:a-z])"),
}
DOUBLES_OK = {"that", "had"}  # "so that that one", "had had": English, not a slip

# Where a date is a fact the text depends on, not history: price and protocol versions.
DATED_CONSTANTS = re.compile(r"AS_OF|PROTOCOL|VERSION")
SQL = re.compile(r"\s*(CREATE|SELECT|INSERT|UPDATE|DELETE)\b")

# OWN_SOURCE (kernel/tools/paths.py) is rewritten on another branch (fix/agent-surface); drop it from here once
# that branch is merged.
KNOWN = {("kernel/tools/paths.py", "OWN_SOURCE")}


def _upper_constants(tree: ast.AST) -> list[tuple[str, str]]:
    """(NAME, text) for every upper-case name bound to a string, at module or class level."""
    out = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef)):
            for stmt in node.body:
                targets = stmt.targets if isinstance(stmt, ast.Assign) else \
                    [stmt.target] if isinstance(stmt, ast.AnnAssign) and stmt.value is not None else []
                for t in targets:
                    if isinstance(t, ast.Name) and t.id.isupper() and isinstance(stmt.value, ast.Constant) \
                            and isinstance(stmt.value.value, str):
                        out.append((t.id, stmt.value.value))
    return out


def _text(node: ast.AST) -> str:
    """A string literal's text, with each f-string field as {}."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(v.value if isinstance(v, ast.Constant) else "{}" for v in node.values)
    return ""


def _raised(tree: ast.AST) -> list[str]:
    """The message of every ``raise X("...")``."""
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
            out += [t for t in (_text(a) for a in node.exc.args) if t]
    return out


def _python_texts() -> list[tuple[str, str]]:
    out = []
    for path in sorted(PKG.rglob("*.py")):
        rel = str(path.relative_to(PKG))
        tree = ast.parse(path.read_text())
        if rel.startswith("recipes/samples/"):  # sample repos' source code, not messages to anyone
            continue
        for name, text in _upper_constants(tree):
            dated = DATED_CONSTANTS.search(name) and re.fullmatch(r"[\d-]+", text)
            if (rel, name) not in KNOWN and not SQL.match(text) and not dated:
                out.append((f"{rel}:{name}", text))
        out += [(f"{rel}: raise", t) for t in _raised(tree)]
    return out


def _tool_texts() -> list[tuple[str, str]]:
    from opentrain import ot
    from opentrain.kernel.tool import Registry
    from opentrain.kernel.tools import artifacts, coding, data, general, ops, research, train

    reg = Registry()
    reg.add(*[t for m in (general, ops, data, train, coding, artifacts, research) for t in m.tools()])
    ot.register(reg)
    out = []

    def walk(where: str, s: object) -> None:
        if isinstance(s, dict):
            if isinstance(s.get("description"), str):
                out.append((where, s["description"]))
            for v in s.values():
                walk(where, v)
        elif isinstance(s, list):
            for v in s:
                walk(where, v)

    for t in reg.tools.values():
        out.append((f"tool {t.name}", t.description))
        walk(f"tool {t.name} schema", t.schema)
    return out


def _doc_texts() -> list[tuple[str, str]]:
    from opentrain.kernel import prompt

    paths = sorted((ROOT / "skills").rglob("*.md")) + sorted((PKG / "agents").glob("*.md")) + \
        sorted((PKG / "slash").glob("*.md"))
    return [(str(p.relative_to(ROOT)), p.read_text()) for p in paths] + [("system prompt", prompt.DEFAULT)]


def _problems(texts: list[tuple[str, str]]) -> list[str]:
    found = []
    for where, text in texts:
        prose = re.sub(r"```.*?```", "", text, flags=re.S)  # code blocks are code
        for what, pattern in BANNED.items():
            for m in pattern.finditer(prose):
                if what == "a doubled word" and m.group(1).lower() in DOUBLES_OK:
                    continue
                found.append(f"{where}: {what}: ...{prose[max(0, m.start() - 40):m.end() + 40]!r}...")
    return found


def test_prompts_skills_and_commands_read_plainly():
    assert _problems(_doc_texts()) == []


def test_tool_descriptions_and_arguments_read_plainly():
    assert _problems(_tool_texts()) == []


def test_messages_and_refusals_read_plainly():
    assert _problems(_python_texts()) == []


def test_the_check_catches_what_it_is_for():
    bad = [("x", "On 2026-12-08 agents spent half their calls reading it."), ("y", "fixed in #108"),
           ("z", "as the bench showed"), ("w", "run the the eval"), ("v", "You will make mistakes unless..."),
           ("u", "COLD START IS NOT A HANG, so wait"), ("t", "NEVER COMPILE FLASH-ATTENTION from source")]
    assert len(_problems(bad)) == 8
    good = [("a", "Prices read 2026-11-27."), ("b", "SWE-bench Verified 73.4%"), ("c", "color #fafaf8"),
            ("d", "so that that one runs"),
            ("e", "- PROXY GAIN: the eval shares the mistake"), ("f", "REPORTING A RUN THAT NEVER RAN: a job")]
    assert _problems(good) == []
