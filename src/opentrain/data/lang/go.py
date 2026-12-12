"""Go: functions and methods found with tree-sitter, tests run with ``go test -json`` per package.

Go refuses to compile a lot of small edits (a variable left unused, an import no longer used, a type that no
longer fits), so ``mutate`` steers clear of the obvious ones and ``read`` marks the rest ``build_error``: a
package that fails to build or vet runs no tests at all, which is not one behaviour changed.
"""

from __future__ import annotations

import json
import random
import re
import shlex
from collections.abc import Callable

from opentrain.data.lang import register
from opentrain.data.lang.base import Adapter, Function, Outcome, replace, text, walk

_GENERATED = re.compile(r"^// Code generated .* DO NOT EDIT\.$", re.M)
_CMP = {"==": "!=", "!=": "==", "<": ">=", ">=": "<", ">": "<=", "<=": ">"}
_BOOL = {"&&": "||", "||": "&&"}
_ARITH = {"+": "-", "-": "+", "*": "/", "/": "*"}
_STRINGS = ("interpreted_string_literal", "raw_string_literal")
_ZERO = {**dict.fromkeys(("int", "int8", "int16", "int32", "int64", "uint", "uint8", "uint16", "uint32",
                          "uint64", "uintptr", "byte", "rune", "float32", "float64"), "0"),
         "string": '""', "bool": "false", "error": "nil"}
_NIL_TYPES = ("pointer_type", "slice_type", "map_type")
_DROPPABLE = ("expression_statement", "assignment_statement", "inc_statement", "dec_statement", "if_statement")
_TRIVIAL = ("int_literal", "float_literal", "interpreted_string_literal", "raw_string_literal", "rune_literal",
            "true", "false", "nil", "identifier")

# ``    calc_test.go:13: Max(3, 1) = 1, want 3``: what t.Error, t.Fatal and friends print (a panic's trace
# lines are ``\t/abs/path/file.go:13 +0x28``, no colon after the line number)
_REPORTED = re.compile(r"^ {4}\S+\.go:\d+: ")
_BUILD_LINE = re.compile(r"^\S+\.go:\d+:\d+: |\[(build|setup) failed\]")


class GoAdapter(Adapter):
    name = "go"
    grammar = "go"
    extensions = (".go",)
    markers = ("go.mod",)

    def is_test(self, path: str) -> bool:
        return path.endswith("_test.go")

    # --- code

    def functions(self, path: str, src: str) -> list[Function]:
        """Top-level functions and methods with a body worth a bug (not ``main``/``init``, not generated code)."""
        if _GENERATED.search(src[:2000]):
            return []
        p = self.parser(path)
        if p is None:
            return []
        b = src.encode()
        out = []
        for n in p.parse(b).root_node.children:
            if n.type not in ("function_declaration", "method_declaration"):
                continue
            name, body = n.child_by_field_name("name"), n.child_by_field_name("body")
            if name is None or body is None or text(b, name) in ("main", "init") or _trivial(body):
                continue
            out.append(Function(text(b, name), n.start_byte, n.end_byte, n))
        return out

    def mutate(self, path: str, src: str, fn: Function, modifier: str, rng: random.Random) -> str | None:
        b = src.encode()
        node = fn.node
        if node is None or node.start_byte != fn.start or node.end_byte != fn.end:
            p = self.parser(path)
            node = next((n for n in walk(p.parse(b).root_node) if n.start_byte == fn.start and n.end_byte == fn.end
                         and n.type in ("function_declaration", "method_declaration")), None) if p else None
        if node is None:
            return None
        make = _MODIFIERS.get(modifier)
        new = make(b, node, rng) if make else None
        if not new or new == src or not self.parses(path, new):
            return None
        return new

    # --- tests

    def test_command(self, project: str, tests: list[str], read: Callable[[str], str | None]) -> str:
        """``go test -json`` on just the packages (folders) holding ``tests``, from the module root."""
        pre = project + "/" if project else ""
        dirs = sorted({t[len(pre):].rpartition("/")[0] for t in tests if t.startswith(pre)})
        pkgs = " ".join(shlex.quote(f"./{d}" if d else ".") for d in dirs) or "./..."
        cmd = f"go test -json -count=1 -timeout=120s {pkgs}"
        return f"cd {shlex.quote(project)} && {cmd}" if project else cmd

    def read(self, code: int, output: str) -> Outcome:
        """Leaf tests (subtests, not the parent that fails with them) named ``import/path::TestName/sub``."""
        status: dict[str, str] = {}
        logs: dict[str, list[str]] = {}
        pkg_fail: set[str] = set()
        build = False
        stray: list[str] = []
        events = 0
        for line in output.splitlines():
            try:
                e = json.loads(line) if line.startswith("{") else None
            except json.JSONDecodeError:
                e = None
            if not isinstance(e, dict) or "Action" not in e:
                if line.strip():
                    stray.append(line.rstrip())
                    build |= bool(_BUILD_LINE.search(line))
                continue
            events += 1
            act, pkg, test = e["Action"], e.get("Package") or e.get("ImportPath") or "", e.get("Test")
            out = e.get("Output") or ""
            if act in ("build-fail",) or e.get("FailedBuild") or "[build failed]" in out or "[setup failed]" in out:
                build = True
            if act == "build-output":
                stray.append(out.rstrip())
            elif test and act == "output":
                logs.setdefault(f"{pkg}::{test}", []).append(out.rstrip("\n"))
            elif test and act in ("pass", "fail", "skip"):
                status[f"{pkg}::{test}"] = act
            elif not test and act == "fail":
                pkg_fail.add(pkg)
        names = set(status)
        leaf = lambda t: not any(o.startswith(t + "/") for o in names)  # noqa: E731
        passed = [t for t, s in status.items() if s == "pass" and leaf(t)]
        failed = [t for t, s in status.items() if s == "fail" and leaf(t)]
        failed_pkgs = {t.split("::")[0] for t in failed}
        # a package that failed with no failing test: it did not load (a panic in init, TestMain, a timeout
        # before any test reported)
        build |= code != 0 and bool(pkg_fail - failed_pkgs)
        reported = [ln.strip() for t in failed for ln in logs.get(t, []) if _REPORTED.match(ln)]
        panics = [ln.strip() for t in failed for ln in logs.get(t, []) if ln.lstrip().startswith("panic: ")]
        errors = [ln for ln in stray if _BUILD_LINE.search(ln) and "[build failed]" not in ln]
        return Outcome(passed=passed, failed=failed, build_error=build, assertion=bool(reported),
                       parsed=events > 0, messages=list(dict.fromkeys(reported + panics + errors))[:6])


register(GoAdapter())


# ---------------------------------------------------------------- modifiers: one exact edit each


def _trivial(body) -> bool:
    stmts = [c for c in body.named_children if c.type == "statement_list"]
    items = [s for s in stmts[0].named_children if s.type != "comment"] if stmts else []
    if not items:
        return True
    if len(items) > 1 or items[0].type != "return_statement":
        return False
    vals = items[0].named_children[0].named_children if items[0].named_children else []
    return all(v.type in _TRIVIAL for v in vals)


def _inside(fn, types: tuple[str, ...]):
    """Nodes of ``types`` in the function's body."""
    body = fn.child_by_field_name("body")
    return [n for n in walk(body) if n.type in types] if body else []


def _own(fn, node) -> bool:
    """``node`` belongs to ``fn`` itself, not to a closure inside it."""
    p = node.parent
    while p is not None and p.id != fn.id:
        if p.type == "func_literal":
            return False
        p = p.parent
    return True


def _swap_op(b: bytes, fn, ops: dict[str, str], rng: random.Random, ok=lambda n: True) -> str | None:
    nodes = [n for n in _inside(fn, ("binary_expression",))
             if (op := n.child_by_field_name("operator")) is not None and op.type in ops and ok(n)]
    if not nodes:
        return None
    op = rng.choice(nodes).child_by_field_name("operator")
    return replace(b.decode(), op.start_byte, op.end_byte, ops[op.type])


def _stringy(n) -> bool:
    """A ``+`` chain with a string literal in it (concatenation, not arithmetic)."""
    if n.type in _STRINGS:
        return True
    if n.type == "parenthesized_expression":
        return any(_stringy(c) for c in n.named_children)
    if n.type == "binary_expression" and n.child_by_field_name("operator").type == "+":
        return _stringy(n.child_by_field_name("left")) or _stringy(n.child_by_field_name("right"))
    return False


def flip_compare(b: bytes, fn, rng: random.Random) -> str | None:
    return _swap_op(b, fn, _CMP, rng)


def flip_bool(b: bytes, fn, rng: random.Random) -> str | None:
    return _swap_op(b, fn, _BOOL, rng)


def swap_arith(b: bytes, fn, rng: random.Random) -> str | None:
    def ok(n) -> bool:
        top = n
        while top.parent is not None and top.parent.type in ("binary_expression", "parenthesized_expression"):
            top = top.parent
        return not _stringy(top)

    return _swap_op(b, fn, _ARITH, rng, ok)


def off_by_one(b: bytes, fn, rng: random.Random) -> str | None:
    def ok(n) -> bool:
        s = text(b, n)
        in_type = n.parent is not None and n.parent.type == "array_type"  # [3]int: a type, not a value
        return s.isdigit() and not (len(s) > 1 and s[0] == "0") and not in_type

    nodes = [n for n in _inside(fn, ("int_literal",)) if ok(n)]
    if not nodes:
        return None
    n = rng.choice(nodes)
    return replace(b.decode(), n.start_byte, n.end_byte, str(int(text(b, n)) + 1))


def invert_if(b: bytes, fn, rng: random.Random) -> str | None:
    conds = [c for n in _inside(fn, ("if_statement",)) if (c := n.child_by_field_name("condition")) is not None]
    if not conds:
        return None
    c = rng.choice(conds)
    return replace(b.decode(), c.start_byte, c.end_byte, f"!({text(b, c)})")


def _locals(fn, b: bytes) -> set[str]:
    """Names the function declares (``:=``, ``var``, ``range``): Go refuses to build when one goes unused."""
    out = set()
    for n in _inside(fn, ("short_var_declaration", "range_clause", "var_spec")):
        if n.type == "var_spec":
            ids = [c for c in n.named_children if c.type == "identifier"]
        else:
            left = n.child_by_field_name("left")
            ids = [] if left is None else [c for c in left.named_children if c.type == "identifier"]
        out.update(text(b, i) for i in ids if text(b, i) != "_")
    return out


def _imports(root, b: bytes) -> set[str]:
    out = set()
    for n in walk(root):
        if n.type == "import_spec":
            alias, path = n.child_by_field_name("name"), n.child_by_field_name("path")
            if alias is not None:
                out.add(text(b, alias))
            elif path is not None:
                out.add(text(b, path).strip('"`').rsplit("/", 1)[-1])
    return out


def _keeps_uses(b: bytes, fn, lo: int, hi: int) -> bool:
    """Removing bytes ``lo:hi`` of ``fn`` leaves every local and import it names still used somewhere else."""
    root = fn
    while root.parent is not None:
        root = root.parent
    local, pkgs = _locals(fn, b), _imports(root, b)
    gone = [n for n in walk(fn) if n.type in ("identifier", "package_identifier") and lo <= n.start_byte < hi]
    for n in gone:
        name = text(b, n)
        if name in local:
            rest = [m for m in walk(fn) if m.type == "identifier" and text(b, m) == name
                    and not lo <= m.start_byte < hi]
            if len(rest) == 1:  # only its declaration would be left (none: declared and used in the cut)
                return False
        elif name in pkgs:
            if not any(m.type in ("identifier", "package_identifier") and text(b, m) == name
                       and not lo <= m.start_byte < hi and m.parent is not None
                       and m.parent.type in ("selector_expression", "qualified_type")
                       for m in walk(root)):
                return False
    return True


def drop_statement(b: bytes, fn, rng: random.Random) -> str | None:
    """Delete one whole-line statement: a call, an assignment, ``x++``, or an ``if`` with no ``else``."""
    def ok(n) -> bool:
        if n.parent is None or n.parent.type != "statement_list":
            return False
        if n.parent.parent is not None and n.parent.parent.parent == fn and len(n.parent.named_children) < 2:
            return False  # the function's only statement
        if n.type == "if_statement" and n.child_by_field_name("alternative") is not None:
            return False
        lo = b.rfind(b"\n", 0, n.start_byte) + 1
        hi = b.find(b"\n", n.end_byte)
        whole = not b[lo:n.start_byte].strip() and not b[n.end_byte:hi if hi >= 0 else len(b)].strip()
        return whole and _keeps_uses(b, fn, n.start_byte, n.end_byte)

    nodes = [n for n in _inside(fn, _DROPPABLE) if ok(n)]
    if not nodes:
        return None
    n = rng.choice(nodes)
    lo = b.rfind(b"\n", 0, n.start_byte) + 1
    hi = b.find(b"\n", n.end_byte) + 1 or len(b)
    return replace(b.decode(), lo, hi, "")


def _result_zeros(b: bytes, fn) -> list[str | None]:
    """The zero value of each result type, None where it is not a simple builtin one."""
    res = fn.child_by_field_name("result")
    if res is None:
        return []
    types = [res] if res.type != "parameter_list" else []
    for d in (res.named_children if res.type == "parameter_list" else []):
        t = d.child_by_field_name("type")
        names = [c for c in d.named_children if c.type == "identifier"]
        types += [t] * max(1, len(names))
    return [_ZERO.get(text(b, t)) if t is not None and t.type == "type_identifier"
            else ("nil" if t is not None and t.type in _NIL_TYPES else None) for t in types]


def return_none(b: bytes, fn, rng: random.Random) -> str | None:
    """Return the result type's zero value (one value of a multi-value return) instead of what it computes."""
    zeros = _result_zeros(b, fn)
    if not zeros:
        return None
    spots = []
    for r in _inside(fn, ("return_statement",)):
        vals = r.named_children[0].named_children if r.named_children else []
        if len(vals) != len(zeros) or not _own(fn, r):
            continue
        spots += [(v, z) for v, z in zip(vals, zeros, strict=True) if z is not None and text(b, v) != z
                  and _keeps_uses(b, fn, v.start_byte, v.end_byte)]
    if not spots:
        return None
    v, z = rng.choice(spots)
    return replace(b.decode(), v.start_byte, v.end_byte, z)


_MODIFIERS = {"flip_compare": flip_compare, "flip_bool": flip_bool, "swap_arith": swap_arith,
              "off_by_one": off_by_one, "invert_if": invert_if, "drop_statement": drop_statement,
              "return_none": return_none}
