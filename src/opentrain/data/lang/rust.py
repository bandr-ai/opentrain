"""Rust: cargo crates, the tests ``cargo test`` runs (``#[cfg(test)]`` modules in the source, ``tests/*.rs``).

Unit tests usually sit in the file they test, under ``#[cfg(test)] mod tests``: no bug goes in such an item
or in a ``#[test]`` fn, and a source file holding one is its own test file (``inline_tests``). Stable cargo
has no machine-readable test output, so ``read`` parses libtest's text: ``test path::name ... ok|FAILED``,
the ``---- name stdout ----`` failure blocks, and the ``Running <target>`` lines that say which test binary
a name belongs to (stdout and stderr are merged so those stay in order).
"""

from __future__ import annotations

import random
import re
import shlex
from collections.abc import Callable
from typing import Any

from opentrain.data.lang import register
from opentrain.data.lang.base import (
    ARITH,
    BOOL,
    CMP,
    Adapter,
    Function,
    Outcome,
    negate,
    of_type,
    replace,
    swap_operator,
)

_TEST_ATTR = re.compile(r"#\s*\[\s*(cfg\s*\(\s*test\s*\)|([\w:]+::)?test\b|bench\b|rstest\b|proptest\b|"
                        r"quickcheck\b)")
_TRIVIAL = {"integer_literal", "float_literal", "string_literal", "boolean_literal", "char_literal",
            "identifier", "self", "field_expression", "reference_expression", "unit_expression"}
_DROPPABLE = {"call_expression", "compound_assignment_expr", "assignment_expression"}
_RETURN_PATH = {"return_expression", "block", "if_expression", "else_clause", "match_arm", "match_block",
                "match_expression", "expression_statement"}

_RUNNING = re.compile(r"^\s*Running (?:unittests )?(\S+)", re.M)
_DOC = re.compile(r"^\s*Doc-tests (\S+)", re.M)
_LINE = re.compile(r"^test (.+?) \.\.\. (ok|FAILED|ignored)\b", re.M)
_RESULT = re.compile(r"^test result: ", re.M)
_BLOCK = re.compile(r"^---- (.+?) stdout ----\n(.*?)(?=^---- .+? stdout ----$|^failures:$|\Z)", re.M | re.S)
_BUILD = re.compile(r"^error(\[E\d+\])?: |could not compile|^error: linking with", re.M)
_ASSERT = re.compile(r"assertion\b.*failed|assertion failed|did not panic as expected|panic did not contain")


def _under(node: Any, top: Any, types: tuple[str, ...]) -> bool:
    n = node.parent
    while n is not None and n != top:
        if n.type in types:
            return True
        n = n.parent
    return False


def _attrs(node: Any) -> list[str]:
    """The attributes on an item: a child ``attributes`` node (newer grammars) or the siblings before it."""
    out = [a.text.decode() for c in node.children if c.type == "attributes"
           for a in c.children if a.type == "attribute_item"]
    sib = node.prev_named_sibling
    while sib is not None and sib.type in ("attribute_item", "line_comment", "block_comment"):
        if sib.type == "attribute_item":
            out.append(sib.text.decode())
        sib = sib.prev_named_sibling
    return out


def _is_test_item(node: Any) -> bool:
    return any(_TEST_ATTR.match(a) for a in _attrs(node))


def _in_test(node: Any) -> bool:
    n = node
    while n is not None:
        if n.type in ("function_item", "mod_item", "impl_item") and _is_test_item(n):
            return True
        n = n.parent
    return False


class Rust(Adapter):
    name = "rust"
    grammar = "rust"
    extensions = (".rs",)
    markers = ("Cargo.toml",)
    supports = ("flip_compare", "flip_bool", "swap_arith", "off_by_one", "invert_if", "drop_statement",
                "return_none")

    # --- files

    def is_test(self, path: str) -> bool:
        parts = path.split("/")
        return "tests" in parts[:-1] or "benches" in parts[:-1] or parts[-1] in ("tests.rs", "test.rs") \
            or parts[-1].endswith("_test.rs")

    def inline_tests(self, path: str, src: str) -> bool:
        """A source file that holds its own unit tests (a ``#[cfg(test)]`` module or ``#[test]`` fns)."""
        p = self.parser(path)
        if not p or "test" not in src:
            return False
        return any(_is_test_item(n) for n in of_type(p.parse(src.encode()).root_node, "mod_item", "function_item"))

    # --- code

    def functions(self, path: str, src: str) -> list[Function]:
        p = self.parser(path)
        if not p:
            return []
        out = []
        for n in of_type(p.parse(src.encode()).root_node, "function_item"):
            body, name = n.child_by_field_name("body"), n.child_by_field_name("name")
            if body is None or name is None or _in_test(n):
                continue
            stmts = body.named_children
            if not stmts or (len(stmts) == 1 and stmts[0].type in _TRIVIAL):
                continue
            out.append(Function(name.text.decode(), n.start_byte, n.end_byte, n))
        return out

    def _fn(self, path: str, src: str, fn: Function) -> Any:
        if fn.node is not None:
            return fn.node
        return next((f.node for f in self.functions(path, src) if f.start == fn.start), None)

    def mutate(self, path: str, src: str, fn: Function, modifier: str, rng: random.Random) -> str | None:
        node = self._fn(path, src, fn)
        if node is None or modifier not in self.supports:
            return None
        body = node.child_by_field_name("body")
        if body is None:
            return None
        new = getattr(self, f"_{modifier}")(src, node, body, rng)
        return new if new and new != src and self.parses(path, new) else None

    def _flip_compare(self, src: str, fn: Any, body: Any, rng: random.Random) -> str | None:
        return swap_operator(src, of_type(body, "binary_expression"), CMP, rng)

    def _flip_bool(self, src: str, fn: Any, body: Any, rng: random.Random) -> str | None:
        return swap_operator(src, of_type(body, "binary_expression"), BOOL, rng)

    def _swap_arith(self, src: str, fn: Any, body: Any, rng: random.Random) -> str | None:
        def ok(n: Any) -> bool:  # ``String + &str`` concatenates: ``-`` would not compile
            return not any(c.type == "string_literal" for c in n.named_children)

        return swap_operator(src, of_type(body, "binary_expression", "compound_assignment_expr"),
                             {**ARITH, "+=": "-=", "-=": "+="}, rng, ok)

    def _off_by_one(self, src: str, fn: Any, body: Any, rng: random.Random) -> str | None:
        lits = [n for n in of_type(body, "integer_literal")
                if re.fullmatch(r"\d[\d_]*([iu](8|16|32|64|128|size))?", n.text.decode())
                and n.parent.type != "field_expression"   # ``pair.1`` is a tuple field, not a number
                and not _under(n, body, ("array_type", "attribute_item", "type_arguments", "macro_invocation"))]
        if not lits:
            return None
        n = rng.choice(lits)
        digits, suffix = re.fullmatch(r"([\d_]+)(\w*)", n.text.decode()).groups()
        return replace(src, n.start_byte, n.end_byte, f"{int(digits.replace('_', '')) + 1}{suffix}")

    def _invert_if(self, src: str, fn: Any, body: Any, rng: random.Random) -> str | None:
        conds = [c for n in of_type(body, "if_expression") if (c := n.child_by_field_name("condition")) is not None
                 and c.type not in ("let_condition", "let_chain")]
        if not conds:
            return None
        c = rng.choice(conds)
        return replace(src, c.start_byte, c.end_byte, negate(c))

    def _drop_statement(self, src: str, fn: Any, body: Any, rng: random.Random) -> str | None:
        if len(body.named_children) < 2:
            return None
        stmts = [s for s in of_type(body, "expression_statement") if s.named_children
                 and s.named_children[0].type in _DROPPABLE and s.text.decode().rstrip().endswith(";")
                 and s.start_point[0] == s.end_point[0]]
        if not stmts:
            return None
        s = rng.choice(stmts)
        b = src.encode()
        lo, hi = s.start_byte, s.end_byte
        line_lo = b.rfind(b"\n", 0, lo) + 1
        line_hi = b.find(b"\n", hi)
        line_hi = len(b) if line_hi < 0 else line_hi + 1
        if not b[line_lo:lo].strip() and not b[hi:line_hi].strip():
            lo, hi = line_lo, line_hi  # alone on its line: the whole line goes
        return replace(src, lo, hi, "")

    def _return_none(self, src: str, fn: Any, body: Any, rng: random.Random) -> str | None:
        ret = fn.child_by_field_name("return_type")
        if ret is None or not re.match(r"(std::option::|core::option::)?Option\s*<", ret.text.decode()):
            return None
        hits = []
        for n in of_type(body, "call_expression"):
            f = n.child_by_field_name("function")
            if f is None or f.text.decode() != "Some" or not self._returned(n, body):
                continue
            hits.append(n)
        if not hits:
            return None
        n = rng.choice(hits)
        return replace(src, n.start_byte, n.end_byte, "None")

    @staticmethod
    def _returned(node: Any, body: Any) -> bool:
        """``node`` is what the function returns: under ``return``, or the tail of the body (through
        ``if``/``match`` arms), not a value built along the way."""
        n = node
        while n is not None and n != body:
            p = n.parent
            if p is None or p.type not in _RETURN_PATH:
                return False
            if p.type == "return_expression":
                return True
            if p.type == "block" and p.named_children[-1] != n:
                return False
            if p.type == "expression_statement" and p.text.decode().rstrip().endswith(";"):
                return False
            n = p
        return n == body

    # --- tests

    def test_command(self, project: str, tests: list[str], read: Callable[[str], str | None]) -> str:
        pre = f"{project}/" if project else ""
        flags: list[str] = []
        for t in tests:
            rel = t[len(pre):] if t.startswith(pre) else t
            parts = rel.split("/")
            if parts[0] == "tests" and len(parts) >= 2:
                name = parts[1].removesuffix(".rs")
                flag = f"--test {shlex.quote(name)}"
            elif parts[0] == "src" and read(f"{pre}src/lib.rs") is not None and not (
                    rel == "src/main.rs" or rel.startswith("src/bin/")):
                flag = "--lib"
            elif parts[0] == "src":
                flag = "--bins"
            else:
                flags = []  # a test this shape cannot name: run them all
                break
            if flag not in flags:
                flags.append(flag)
        cmd = " ".join(["cargo test --no-fail-fast --color never", *flags]) + " 2>&1"
        return f"cd {shlex.quote(project)} && {cmd}" if project else cmd

    def read(self, code: int, output: str) -> Outcome:
        out = Outcome()
        # which test binary each line belongs to: the source it was built from (``src/lib.rs``, ``tests/x.rs``)
        marks = sorted([(m.start(), m.group(1)) for m in _RUNNING.finditer(output)]
                       + [(m.start(), "") for m in _DOC.finditer(output)])

        def where(pos: int) -> str:
            cur = ""
            for at, name in marks:
                if at > pos:
                    break
                cur = name
            return cur

        def full(name: str, pos: int) -> str:
            w = where(pos)
            return f"{w}::{name}" if w and not w.startswith("target/") else name

        names: dict[str, str] = {}   # bare name -> full name, for the failure blocks
        for m in _LINE.finditer(output):
            name, status = m.group(1), m.group(2)
            fn = full(name, m.start())
            names.setdefault(name, fn)
            if status == "ok":
                out.passed.append(fn)
            elif status == "FAILED":
                out.failed.append(fn)
        out.passed = list(dict.fromkeys(out.passed))
        out.failed = list(dict.fromkeys(out.failed))
        for m in _BLOCK.finditer(output):
            name, body = m.group(1), m.group(2)
            msg = _panic(body)
            if _ASSERT.search(msg):
                out.assertion = True
            if msg and len(out.messages) < 5:
                out.messages.append(f"{names.get(name, name)}: {msg}")
        if not out.passed and not out.failed and _BUILD.search(output):
            out.build_error = True
            errs = [ln.strip() for ln in output.splitlines() if re.match(r"error(\[E\d+\])?: ", ln)]
            out.messages = errs[:5]
        out.parsed = bool(out.passed or out.failed or out.build_error or _RESULT.search(output))
        return out


def _panic(block: str) -> str:
    """The panic message in a failure block, both formats: ``panicked at file:l:c:\\nmsg`` (Rust 1.73+) and
    ``panicked at 'msg', file:l:c``."""
    m = re.search(r"panicked at '(.*?)', \S+:\d+:\d+", block, re.S)
    if m:
        return m.group(1).strip().splitlines()[0] if m.group(1).strip() else ""
    m = re.search(r"panicked at \S+:\d+:\d+:\n(.*)", block)
    if m:
        lines = [ln.rstrip() for ln in block[m.start(1):].splitlines()]
        keep = []
        for ln in lines:
            if not ln or ln.startswith(("note:", "stack backtrace:", "thread ")):
                break
            keep.append(ln.strip())
        return " ".join(keep)[:300]
    m = re.search(r"note: test did not panic as expected.*", block)
    return m.group(0) if m else ""


register(Rust())
