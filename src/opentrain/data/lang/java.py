"""Java: Maven or Gradle projects, JUnit tests (``src/test/java``, ``*Test.java``), read from the JUnit XML.

The runner's console is not a stable format, so the test command prints the XML reports after the run
(``target/surefire-reports`` for Maven, ``build/test-results/test`` for Gradle) and keeps the runner's exit
code; ``read`` takes the ``<testcase>`` elements from that, and the console only for a build that did not
compile. The reports' ``<properties>`` (every system property, kilobytes a file) are cut on the way out.
"""

from __future__ import annotations

import html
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

_PRIMITIVE = {"integral_type", "floating_point_type", "boolean_type", "void_type"}
_TRIVIAL = {"identifier", "field_access", "this", "decimal_integer_literal", "string_literal", "true", "false",
            "null_literal", "character_literal", "decimal_floating_point_literal"}
_DROPPABLE = {"method_invocation", "assignment_expression", "update_expression"}
_SCOPE = {"lambda_expression", "class_body", "method_declaration", "constructor_declaration"}

_CASE = re.compile(r"<testcase\b([^>]*?)(?:/>|>(.*?)</testcase>)", re.S)
_ATTR = re.compile(r'(\w+)="([^"]*)"')
_PROBLEM = re.compile(r"<(failure|error)\b([^>]*?)(?:/>|>)", re.S)
_BUILD = re.compile(r"COMPILATION ERROR|Compilation failure|cannot find symbol|compileJava FAILED|"
                    r"compileTestJava FAILED|Compilation failed|error: (incompatible types|';' expected)")
_ASSERT = re.compile(r"Assert|ComparisonFailure|MultipleFailures|opentest4j")
_NO_PROPERTIES = "sed -e '/<property /d' -e '/<\\/\\?properties>/d' -e '/<properties\\/>/d'"


def _attrs(s: str) -> dict[str, str]:
    return {k: html.unescape(v) for k, v in _ATTR.findall(s)}


def _scope(node: Any, top: Any) -> bool:
    """``node`` belongs to the method ``top`` itself, not a lambda or a class declared inside it."""
    n = node.parent
    while n is not None and n != top:
        if n.type in _SCOPE:
            return False
        n = n.parent
    return True


class Java(Adapter):
    name = "java"
    grammar = "java"
    extensions = (".java",)
    markers = ("pom.xml", "build.gradle", "build.gradle.kts")
    supports = ("flip_compare", "flip_bool", "swap_arith", "off_by_one", "invert_if", "drop_statement",
                "return_none")

    # --- files

    def is_test(self, path: str) -> bool:
        base = path.rsplit("/", 1)[-1]
        return "src/test/" in f"/{path}" or bool(re.fullmatch(r"(\w+(Tests?|IT|TestCase)|Test\w+)\.java", base))

    # --- code

    def functions(self, path: str, src: str) -> list[Function]:
        p = self.parser(path)
        if not p:
            return []
        out = []
        for n in of_type(p.parse(src.encode()).root_node, "method_declaration", "constructor_declaration"):
            body, name = n.child_by_field_name("body"), n.child_by_field_name("name")
            if body is None or name is None or self._trivial(body):
                continue
            out.append(Function(name.text.decode(), n.start_byte, n.end_byte, n))
        return out

    @staticmethod
    def _trivial(body: Any) -> bool:
        """No statements, or one that returns a field or constant (a getter) or sets a field (a setter)."""
        stmts = body.named_children
        if not stmts:
            return True
        if len(stmts) > 1:
            return False
        s = stmts[0]
        if s.type == "return_statement":
            return not s.named_children or s.named_children[0].type in _TRIVIAL
        if s.type == "expression_statement" and s.named_children[0].type == "assignment_expression":
            rhs = s.named_children[0].child_by_field_name("right")
            return rhs is not None and rhs.type in _TRIVIAL
        return False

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
        def ok(n: Any) -> bool:  # ``"a" + x`` concatenates: ``-`` would not compile
            return not any(c.type == "string_literal" for c in n.named_children)

        return swap_operator(src, of_type(body, "binary_expression", "assignment_expression"),
                             {**ARITH, "+=": "-=", "-=": "+="}, rng, ok)

    def _off_by_one(self, src: str, fn: Any, body: Any, rng: random.Random) -> str | None:
        lits = [n for n in of_type(body, "decimal_integer_literal")
                if re.fullmatch(r"\d[\d_]*[lL]?", n.text.decode()) and not self._in(n, body, "annotation")]
        if not lits:
            return None
        n = rng.choice(lits)
        digits, suffix = re.fullmatch(r"([\d_]+)([lL]?)", n.text.decode()).groups()
        return replace(src, n.start_byte, n.end_byte, f"{int(digits.replace('_', '')) + 1}{suffix}")

    @staticmethod
    def _in(node: Any, top: Any, *types: str) -> bool:
        n = node.parent
        while n is not None and n != top:
            if n.type in types:
                return True
            n = n.parent
        return False

    def _invert_if(self, src: str, fn: Any, body: Any, rng: random.Random) -> str | None:
        conds = [c for n in of_type(body, "if_statement") if (c := n.child_by_field_name("condition")) is not None]
        if not conds:
            return None
        c = rng.choice(conds)
        return replace(src, c.start_byte, c.end_byte, negate(c))

    def _drop_statement(self, src: str, fn: Any, body: Any, rng: random.Random) -> str | None:
        if len(body.named_children) < 2:
            return None
        stmts = [s for s in of_type(body, "expression_statement") if s.named_children
                 and s.named_children[0].type in _DROPPABLE and s.start_point[0] == s.end_point[0]]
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
        typ = fn.child_by_field_name("type")   # None for a constructor
        if typ is None or typ.type in _PRIMITIVE:
            return None
        rets = [r for r in of_type(body, "return_statement") if r.named_children
                and r.named_children[0].type != "null_literal" and _scope(r, fn)]
        if not rets:
            return None
        v = rng.choice(rets).named_children[0]
        return replace(src, v.start_byte, v.end_byte, "null")

    # --- tests

    def test_command(self, project: str, tests: list[str], read: Callable[[str], str | None]) -> str:
        pre = f"{project}/" if project else ""
        classes = list(dict.fromkeys(t.rsplit("/", 1)[-1].removesuffix(".java") for t in tests if t.endswith(".java")))
        if read(f"{pre}pom.xml") is None and (read(f"{pre}build.gradle") is not None
                                              or read(f"{pre}build.gradle.kts") is not None):
            reports = "build/test-results/test"
            run = "gradle --no-daemon -q --offline test" + "".join(f" --tests {shlex.quote(c)}" for c in classes)
        else:
            reports = "target/surefire-reports"
            only = f" -Dtest={shlex.quote(','.join(classes))}" if classes else ""
            run = (f"mvn -q -B -o test{only} -DfailIfNoTests=false -Dsurefire.failIfNoSpecifiedTests=false"
                   " -DtrimStackTrace=true")
        cmd = (f"rm -rf {reports}; {run} 2>&1; code=$?; "
               f"cat {reports}/TEST-*.xml 2>/dev/null | {_NO_PROPERTIES}; exit $code")
        return f"cd {shlex.quote(project)} && {{ {cmd}; }}" if project else cmd

    def read(self, code: int, output: str) -> Outcome:
        out = Outcome()
        for m in _CASE.finditer(output):
            a = _attrs(m.group(1))
            if "name" not in a:
                continue
            name = f"{a['classname']}::{a['name']}" if a.get("classname") else a["name"]
            inner = m.group(2) or ""
            if re.search(r"<skipped\b", inner):
                continue
            prob = _PROBLEM.search(inner)
            if not prob:
                out.passed.append(name)
                continue
            out.failed.append(name)
            p = _attrs(prob.group(2))
            kind = p.get("type", "")
            if prob.group(1) == "failure" and (not kind or _ASSERT.search(kind)):
                out.assertion = True
            if len(out.messages) < 5:
                msg = " ".join(p.get("message", "").split())[:300]
                out.messages.append(f"{name}: {kind.rsplit('.', 1)[-1]}{': ' + msg if msg else ''}")
        out.passed = list(dict.fromkeys(out.passed))
        out.failed = list(dict.fromkeys(out.failed))
        if not out.passed and not out.failed and _BUILD.search(output):
            out.build_error = True
            errs = [ln.strip() for ln in output.splitlines()
                    if re.search(r"\.java:\[?\d+[,:\]]", ln) and ("ERROR" in ln or "error:" in ln)]
            out.messages = list(dict.fromkeys(errs))[:5]
        out.parsed = bool(out.passed or out.failed or out.build_error or "<testsuite" in output)
        return out


register(Java())
