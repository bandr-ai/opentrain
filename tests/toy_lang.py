"""Throwaway adapters for the generated-task tests: JavaScript with node's own test runner (no npm packages, so
its image builds offline from node:22), and a Rust stand-in that only finds functions (never run)."""

from __future__ import annotations

import random
import re
import shlex

from opentrain.data.lang.base import Adapter, Function, Outcome, replace, text, walk

_CMP = {"<": ">=", ">": "<=", "<=": ">", ">=": "<", "===": "!==", "!==": "==="}
_ARITH = {"+": "-", "-": "+", "*": "/"}
_TAP = re.compile(r"^(not )?ok \d+ - (.+?)(?: # .*)?$", re.M)


class ToyJS(Adapter):
    name = "toyjs"
    grammar = "javascript"
    extensions = (".js",)
    markers = ("package.json",)
    supports = ("flip_compare", "swap_arith", "off_by_one", "return_none")

    def is_test(self, path: str) -> bool:
        return path.endswith(".test.js")

    def functions(self, path: str, src: str) -> list[Function]:
        b = src.encode()
        out = []
        for n in walk(self.parser(path).parse(b).root_node):
            if n.type in ("function_declaration", "method_definition"):
                name = n.child_by_field_name("name")
                if name is not None:
                    out.append(Function(text(b, name), n.start_byte, n.end_byte, n))
        return out

    def mutate(self, path: str, src: str, fn: Function, modifier: str, rng: random.Random) -> str | None:
        b = src.encode()
        nodes = list(walk(fn.node))
        if modifier in ("flip_compare", "swap_arith"):
            table = _CMP if modifier == "flip_compare" else _ARITH
            ops = [o for n in nodes if n.type == "binary_expression" and (o := n.child_by_field_name("operator"))
                   is not None and text(b, o) in table]
            if not ops:
                return None
            o = rng.choice(ops)
            return replace(src, o.start_byte, o.end_byte, table[text(b, o)])
        if modifier == "off_by_one":
            nums = [n for n in nodes if n.type == "number" and text(b, n).isdigit()]
            if not nums:
                return None
            n = rng.choice(nums)
            return replace(src, n.start_byte, n.end_byte, str(int(text(b, n)) + 1))
        if modifier == "return_none":
            rets = [n for n in nodes if n.type == "return_statement" and n.named_child_count]
            if not rets:
                return None
            v = rng.choice(rets).named_children[0]
            return replace(src, v.start_byte, v.end_byte, "undefined")
        return None

    def test_command(self, project, tests, read) -> str:
        rel = [t[len(project) + 1:] if project and t.startswith(project + "/") else t for t in tests]
        cmd = "node --test --test-reporter=tap " + " ".join(shlex.quote(t) for t in rel)
        return f"cd {shlex.quote(project)} && {cmd}" if project else cmd

    def read(self, code: int, output: str) -> Outcome:
        o = Outcome()
        for m in _TAP.finditer(output):
            (o.failed if m.group(1) else o.passed).append(m.group(2))
        o.parsed = "TAP version" in output
        o.assertion = "ERR_ASSERTION" in output
        # a test file that does not load fails as one test named after the file
        o.build_error = bool(o.failed) and all(f.endswith(".js") for f in o.failed)
        o.messages = [m.strip(" '\"") for m in re.findall(r"^\s+error: (?:\|-\n\s+)?(.+)$", output, re.M)][:6]
        return o


class ToyRust(Adapter):
    """Functions by a regex and brace count; enough for candidates and the inline-tests rules."""

    name = "toyrust"
    extensions = (".rs",)
    markers = ("Cargo.toml",)

    def is_test(self, path: str) -> bool:
        return path.startswith("tests/") or "/tests/" in path

    def functions(self, path: str, src: str) -> list[Function]:
        b = src.encode()
        out = []
        for m in re.finditer(rb"fn (\w+)\([^)]*\)[^{]*\{", b):
            depth, i = 1, m.end()
            while depth and i < len(b):
                depth += {ord("{"): 1, ord("}"): -1}.get(b[i], 0)
                i += 1
            out.append(Function(m.group(1).decode(), m.start(), i))
        return out

    def test_command(self, project, tests, read) -> str:
        return "cargo test"

    def read(self, code: int, output: str) -> Outcome:
        return Outcome()
