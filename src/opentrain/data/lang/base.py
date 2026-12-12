"""What generated tasks need from a language: where the code and tests are, small exact bugs, and how to
run and read its tests.

Python keeps its own path in ``data/synth.py`` (the stdlib AST, pytest on the host). Every other language
is an ``Adapter``: tree-sitter finds functions and the places a bug can go, each bug is one exact edit of
the source (the diff is the bug and nothing else), and the tests run in the task's own Docker image
(``data/envs.py``), the one Harbor grades in. ``read`` turns a test run into per-test outcomes, the same
way at generation and at grading.
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache
from typing import Any

MODIFIERS = ("flip_compare", "flip_bool", "swap_arith", "off_by_one", "invert_if", "drop_statement",
             "return_none")
"""The bug kinds, the same names as Python's (``synth.MODIFIERS``), so difficulty and reports read alike.
An adapter may support only some (Go has no ``None`` to return)."""

SKIP_DIRS = re.compile(r"(^|/)(\.?venv|node_modules|site-packages|build|dist|target|vendor|\.git|__pycache__"
                       r"|coverage|\.next|out|migrations|testdata|fixtures?|__mocks__|generated)(/|$)")


@dataclass(frozen=True)
class Function:
    """A function or method in a source file: byte offsets into the UTF-8 source."""
    name: str
    start: int
    end: int
    node: Any = field(default=None, compare=False, repr=False)   # the tree-sitter node, for ``mutate``


@dataclass
class Outcome:
    """A test run, read: the tests by outcome, named the same way every run (``file::name`` or the
    runner's own full name), and whether it stopped before any test ran its assertions."""
    passed: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    build_error: bool = False
    """Did not compile, import or load: the bug broke the build, not one behaviour."""
    assertion: bool = False
    """At least one failure is an assertion or expectation (not only a thrown error)."""
    parsed: bool = True
    """The output had the shape expected; False: the runner printed something unreadable."""
    messages: list[str] = field(default_factory=list)
    """A few failure lines, for the instruction that shows the error."""


class Adapter:
    """One language. Subclasses set the class attributes and implement the methods marked so."""

    name: str = ""                       # "js", "go", "rust", "java"
    grammar: str | dict[str, str] = ""   # tree-sitter-language-pack name, or extension -> name
    extensions: tuple[str, ...] = ()     # source files this adapter reads
    markers: tuple[str, ...] = ()        # project manifests (package.json, go.mod, Cargo.toml, pom.xml)
    supports: tuple[str, ...] = MODIFIERS

    # --- files

    def is_test(self, path: str) -> bool:
        """A test file (never given a bug; its tests are the verifier)."""
        raise NotImplementedError

    def is_source(self, path: str) -> bool:
        return path.endswith(self.extensions) and not self.is_test(path) and not SKIP_DIRS.search(path)

    def inline_tests(self, path: str, src: str) -> bool:
        """A source file that also holds tests (Rust's ``#[cfg(test)]`` modules): it is one of its own
        functions' test files, and the grader restores its test part from the reference."""
        return False

    def project(self, files: list[str], path: str) -> str:
        """The folder of the project ``path`` belongs to (the nearest marker), "" for the repo root."""
        parts = path.split("/")[:-1]
        for i in range(len(parts), 0, -1):
            d = "/".join(parts[:i])
            if any(f"{d}/{m}" in files for m in self.markers):
                return d
        return ""

    # --- code

    def parser(self, path: str):
        name = self.grammar if isinstance(self.grammar, str) else next(
            (g for ext, g in self.grammar.items() if path.endswith(ext)), "")
        return _parser(name) if name else None

    def parses(self, path: str, src: str) -> bool:
        """The edited source still parses with no error node (a bug must change behaviour, not syntax)."""
        p = self.parser(path)
        return bool(p) and not p.parse(src.encode()).root_node.has_error

    def functions(self, path: str, src: str) -> list[Function]:
        """Functions and methods worth a bug: a body of more than a bare return of a constant. Implement."""
        raise NotImplementedError

    def mutate(self, path: str, src: str, fn: Function, modifier: str, rng: random.Random) -> str | None:
        """``src`` with one exact edit of kind ``modifier`` inside ``fn``, or None when there is no place for
        it. Never touches anything outside the function. Implement."""
        raise NotImplementedError

    # --- tests

    def test_command(self, project: str, tests: list[str], read: Callable[[str], str | None]) -> str:
        """The command that runs just ``tests`` (repo-relative files) with machine-readable output, run from
        the repo root (``cd project && ...`` when it is a subfolder). Frozen: the runner itself, not a script
        from a manifest the attempt could edit. ``read(path)`` gives a repo file at the task's commit (None if
        absent). Implement."""
        raise NotImplementedError

    def read(self, code: int, output: str) -> Outcome:
        """Per-test outcomes of a run of ``test_command``. Implement."""
        raise NotImplementedError


@cache
def _parser(name: str):
    from tree_sitter import Parser
    from tree_sitter_language_pack import get_language

    return Parser(get_language(name))


def text(src: bytes, node: Any) -> str:
    return src[node.start_byte:node.end_byte].decode()


def walk(node: Any):
    stack = [node]
    while stack:
        n = stack.pop()
        yield n
        stack.extend(reversed(n.children))


def replace(src: str, lo: int, hi: int, new: str) -> str:
    """``src`` with bytes ``lo:hi`` replaced (tree-sitter offsets are bytes, not characters)."""
    b = src.encode()
    return (b[:lo] + new.encode() + b[hi:]).decode()


# --- edits shared by the tree-sitter languages whose binary expressions name their ``operator``

CMP = {"==": "!=", "!=": "==", "<": ">=", ">=": "<", ">": "<=", "<=": ">"}
BOOL = {"&&": "||", "||": "&&"}
ARITH = {"+": "-", "-": "+", "*": "/", "/": "*"}


def of_type(node: Any, *types: str) -> list[Any]:
    return [n for n in walk(node) if n.type in types]


def swap_operator(src: str, nodes: list[Any], pairs: dict[str, str], rng: random.Random,
                  ok: Callable[[Any], bool] = lambda n: True) -> str | None:
    """``src`` with the operator of one of ``nodes`` (binary expressions) swapped for its pair in ``pairs``."""
    ops = [op for n in nodes if ok(n) and (op := n.child_by_field_name("operator")) is not None
           and op.type in pairs]
    if not ops:
        return None
    op = rng.choice(ops)
    return replace(src, op.start_byte, op.end_byte, pairs[op.type])


def negate(cond: Any) -> str:
    """The text of a condition, negated: ``!x`` loses its ``!``, anything else becomes ``!(...)``."""
    t = cond.text.decode()
    inner = cond.named_children[0] if cond.type == "parenthesized_expression" and cond.named_children else None
    if cond.type == "unary_expression" and t.startswith("!") and cond.named_children:
        x = cond.named_children[-1]
        if x.type == "parenthesized_expression" and x.named_children:
            x = x.named_children[0]
        return x.text.decode()
    if inner is not None:  # Java's ``if (x)``: the parentheses are the statement's own
        return f"({negate(inner)})"
    return f"!({t})"
