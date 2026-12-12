"""JavaScript and TypeScript: tree-sitter for the code, vitest or jest (JSON report) for the tests.

The test command runs the project's own runner binary (``npx --no``: never a ``package.json`` script the
attempt could edit) on just the given files, writes the runner's JSON report to ``REPORT`` and prints a
compact copy of it after the marker ``@@OT-JSON`` (test files repo-relative, stack lines and colours cut),
so a run's tail holds the whole result. ``read`` takes that line, or any jest-shaped JSON report in the
output (vitest writes the same shape).
"""

from __future__ import annotations

import json
import random
import re
import shlex
from collections.abc import Callable
from typing import Any

from opentrain.data.lang import register
from opentrain.data.lang.base import Adapter, Function, Outcome, replace, text, walk

REPORT = "/tmp/ot-test.json"
LOG = "/tmp/ot-test.log"
MARK = "@@OT-JSON "

_TEST = re.compile(r"\.(test|spec)\.[cm]?[jt]sx?$|(^|/)(__tests__|tests?)/")
_FUNC = {"function_declaration", "generator_function_declaration", "function_expression", "function",
         "arrow_function", "method_definition", "generator_function"}
_CMP = {"===": "!==", "!==": "===", "==": "!=", "!=": "==", "<": ">=", ">=": "<", ">": "<=", "<=": ">"}
_BOOL = {"&&": "||", "||": "&&"}
_ARITH = {"+": "-", "-": "+", "*": "/", "/": "*"}
_CONST = {"number", "string", "true", "false", "null", "undefined", "template_string", "regex"}
_STRINGY = {"string", "template_string"}
_STATEMENTS = {"expression_statement"}

# compacts the runner's report: repo-relative file names, failure messages without stack lines or colours
_COMPACT = (
    'const fs=require("fs"),path=require("path");let j;'
    'try{j=JSON.parse(fs.readFileSync("' + REPORT + '","utf8"))}catch(e){console.log("@@OT-JSON-MISSING");'
    'process.exit(0)}const pre=process.argv[1]||"";'
    'const cut=s=>String(s||"").replace(/\\x1b\\[[0-9;]*m/g,"").split("\\n").filter(l=>!/^\\s+at /.test(l))'
    '.join("\\n").trim().slice(0,400);'
    'const out={numTotalTests:j.numTotalTests,numFailedTests:j.numFailedTests,'
    'numRuntimeErrorTestSuites:j.numRuntimeErrorTestSuites,testResults:(j.testResults||[]).map(r=>({'
    'name:path.join(pre,path.relative(process.cwd(),r.name||r.testFilePath||"")),status:r.status,'
    'message:(r.assertionResults||[]).some(a=>a.status==="failed")?"":cut(r.message||r.failureMessage),'
    'assertionResults:(r.assertionResults||[]).map(a=>'
    'a.status==="failed"?{fullName:a.fullName,status:a.status,failureMessages:(a.failureMessages||[])'
    '.slice(0,2).map(cut)}:{fullName:a.fullName,status:a.status})}))};'
    'console.log("\\n' + MARK + '"+JSON.stringify(out));'
)

_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_ASSERT = re.compile(r"AssertionError|\bexpect\(|^\s*Expected\b|\bexpected\b.*\bto (be|equal|have|throw|match|"
                     r"contain|deep|strictly)|\bto(Be|Equal|StrictEqual|Throw|Match|Contain|HaveLength)\b",
                     re.M | re.I)
_BUILD = re.compile(r"SyntaxError|Transform failed|Failed to (load|resolve|parse)|Cannot find module|"
                    r"Test suite failed to run|Unexpected token|Expected .* but found|ERR_MODULE_NOT_FOUND|"
                    r"No test files? found|Your test suite must contain", re.I)


class JsAdapter(Adapter):
    name = "js"
    grammar = {".tsx": "tsx", ".ts": "typescript", ".mts": "typescript", ".cts": "typescript",
               ".jsx": "javascript", ".mjs": "javascript", ".cjs": "javascript", ".js": "javascript"}
    extensions = (".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".mts", ".cts")
    markers = ("package.json",)

    # --- files

    def is_test(self, path: str) -> bool:
        return bool(_TEST.search(path))

    def is_source(self, path: str) -> bool:
        return super().is_source(path) and not path.endswith(".d.ts") and not re.search(
            r"(^|/)[^/]*\.(config|min)\.[cm]?[jt]sx?$", path)

    # --- code

    def functions(self, path: str, src: str) -> list[Function]:
        p = self.parser(path)
        if not p:
            return []
        b = src.encode()
        out = []
        for n in walk(p.parse(b).root_node):
            if n.type not in _FUNC:
                continue
            name = _name(b, n)
            if not name or name == "constructor" or _trivial(n):
                continue
            out.append(Function(name, n.start_byte, n.end_byte, n))
        return out

    def mutate(self, path: str, src: str, fn: Function, modifier: str, rng: random.Random) -> str | None:
        b = src.encode()
        node = fn.node
        if node is None:  # a Function made without a node: find it again by its offsets
            node = next((f.node for f in self.functions(path, src) if (f.start, f.end) == (fn.start, fn.end)), None)
            if node is None:
                return None
        edit = _EDITS[modifier](b, node, rng) if modifier in _EDITS else None
        if not edit:
            return None
        lo, hi, new = edit
        if lo < fn.start or hi > fn.end:
            return None
        out = replace(src, lo, hi, new)
        return out if out != src and self.parses(path, out) else None

    # --- tests

    def test_command(self, project: str, tests: list[str], read: Callable[[str], str | None]) -> str:
        rel = [t[len(project) + 1:] if project and t.startswith(project + "/") else t for t in tests]
        files = " ".join(shlex.quote(t) for t in rel)
        runner = runner_of(project, read)
        show = f"node -e {shlex.quote(_COMPACT)} {shlex.quote(project)}"
        # ``--``: the runner's flags are not npm's (npm takes ``--json`` for itself otherwise)
        if runner == "vitest":
            run = f"npx --no -- vitest run --reporter=json --outputFile={REPORT} {files} > {LOG} 2>&1"
        elif runner == "mocha":  # its JSON reporter writes to stdout, with anything the tests print
            run, show = f"npx --no -- mocha --reporter=json {files} > {REPORT} 2> {LOG}", f"cat {REPORT}"
        else:
            run = f"npx --no -- jest --ci --watchAll=false --json --outputFile={REPORT} --runTestsByPath {files} > {LOG} 2>&1"
        # the runner's own console output, cut to its last lines: the report after it is what ``read`` reads
        body = (f"rm -f {REPORT}; CI=1 FORCE_COLOR=0 NO_COLOR=1 {run}; code=$?; tail -n 25 {LOG}; "
                f"{show}; exit $code")
        return f"cd {shlex.quote(project)} && ({body})" if project else f"({body})"

    def read(self, code: int, output: str) -> Outcome:
        report = _report(output)
        if report is None:
            return Outcome(build_error=code != 0, parsed=False, messages=_tail(output))
        if "stats" in report and "testResults" not in report:
            return _mocha(report)
        o = Outcome()
        for r in report.get("testResults") or []:
            file = _relative(str(r.get("name") or r.get("testFilePath") or ""))
            tests = r.get("assertionResults") or []
            msg = _ANSI.sub("", str(r.get("message") or r.get("failureMessage") or ""))
            if r.get("status") == "failed" and (not tests or (_BUILD.search(msg) and not any(
                    t.get("status") == "failed" for t in tests))):
                o.build_error = True
                o.messages += _lines(msg)[:3]
            for t in tests:
                name = f"{file}::{t.get('fullName') or t.get('title') or ''}".strip()
                if t.get("status") == "passed":
                    o.passed.append(name)
                elif t.get("status") == "failed":
                    o.failed.append(name)
                    first = _ANSI.sub("", "\n".join(t.get("failureMessages") or []))
                    if _ASSERT.search(_head(first)):
                        o.assertion = True
                    if len(o.messages) < 8:
                        o.messages += _lines(first)[:3]
        if not o.passed and not o.failed:
            o.build_error = True
        o.passed, o.failed = list(dict.fromkeys(o.passed)), list(dict.fromkeys(o.failed))
        o.messages = o.messages[:8]
        return o


def runner_of(project: str, read: Callable[[str], str | None]) -> str:
    """vitest, jest or mocha: the project's dependencies first, then its config files, then its test script."""
    pre = f"{project}/" if project else ""
    try:
        pkg = json.loads(read(pre + "package.json") or "{}")
    except json.JSONDecodeError:
        pkg = {}
    deps = {**(pkg.get("dependencies") or {}), **(pkg.get("devDependencies") or {})}
    for r in ("vitest", "jest", "mocha"):
        if r in deps:
            return r
    if any(k in deps for k in ("ts-jest", "babel-jest", "@jest/core", "jest-environment-jsdom")) or "jest" in pkg:
        return "jest"
    for r in ("vitest", "jest"):
        if any(read(f"{pre}{r}.config.{e}") is not None for e in ("ts", "mts", "js", "mjs", "cjs", "json")):
            return r
    script = str((pkg.get("scripts") or {}).get("test", ""))
    return next((r for r in ("vitest", "mocha") if r in script), "jest")


# ---------------------------------------------------------------- functions


def _name(b: bytes, n: Any) -> str:
    if n.type in ("function_declaration", "generator_function_declaration", "method_definition"):
        f = n.child_by_field_name("name")
        return text(b, f) if f else ""
    parent = n.parent
    if parent is None:
        return ""
    if parent.type == "variable_declarator":
        f = parent.child_by_field_name("name")
    elif parent.type == "pair":
        f = parent.child_by_field_name("key")
    elif parent.type in ("assignment_expression", "public_field_definition", "field_definition"):
        f = parent.child_by_field_name("left") or parent.child_by_field_name("name") \
            or parent.child_by_field_name("property")
    else:
        f = n.child_by_field_name("name")
    if f is None:
        return ""
    name = text(b, f).strip("'\"")
    return name.rsplit(".", 1)[-1] if re.fullmatch(r"[\w$.]+", name) else ""


def _trivial(n: Any) -> bool:
    """Nothing worth a bug: an empty body, a lone statement that is not a return, or a return of a constant."""
    body = n.child_by_field_name("body")
    if body is None:
        return True
    if body.type != "statement_block":  # an arrow's expression body
        return body.type in _CONST or body.type == "identifier"
    stmts = [c for c in body.named_children if c.type != "comment"]
    if not stmts:
        return True
    if len(stmts) == 1:
        s = stmts[0]
        if s.type != "return_statement":
            return True
        v = s.named_children[0] if s.named_children else None
        return v is None or v.type in _CONST or v.type == "identifier"
    return False


# ---------------------------------------------------------------- modifiers: (lo, hi, new) inside the function


def _op(n: Any) -> Any:
    return n.child_by_field_name("operator")


def _binary(b: bytes, node: Any, table: dict[str, str], rng: random.Random, ok=lambda n: True):
    spots = [n for n in walk(node) if n.type == "binary_expression" and _op(n) is not None
             and _op(n).type in table and ok(n)]
    if not spots:
        return None
    o = _op(rng.choice(spots))
    return o.start_byte, o.end_byte, table[o.type]


def flip_compare(b: bytes, node: Any, rng: random.Random):
    return _binary(b, node, _CMP, rng)


def flip_bool(b: bytes, node: Any, rng: random.Random):
    return _binary(b, node, _BOOL, rng)


def swap_arith(b: bytes, node: Any, rng: random.Random):
    def numeric(n: Any) -> bool:  # ``"a" + x`` joins strings: swapping it to ``-`` is no small bug
        sides = (n.child_by_field_name("left"), n.child_by_field_name("right"))
        return not any(s is not None and s.type in _STRINGY for s in sides)
    return _binary(b, node, _ARITH, rng, numeric)


def off_by_one(b: bytes, node: Any, rng: random.Random):
    spots = [n for n in walk(node) if n.type == "number" and re.fullmatch(r"\d+", text(b, n))
             and not (n.parent is not None and n.parent.type == "literal_type")]  # a type, not a value
    if not spots:
        return None
    n = rng.choice(spots)
    return n.start_byte, n.end_byte, str(int(text(b, n)) + 1)


def invert_if(b: bytes, node: Any, rng: random.Random):
    spots = [n.child_by_field_name("condition") for n in walk(node) if n.type == "if_statement"]
    spots = [c for c in spots if c is not None and c.type == "parenthesized_expression" and c.named_children]
    if not spots:
        return None
    c = rng.choice(spots)
    inner = c.named_children[0]
    return inner.start_byte, inner.end_byte, f"!({text(b, inner)})"


def drop_statement(b: bytes, node: Any, rng: random.Random):
    """Delete one single-line expression statement (an assignment, an update, a call) from a block of two or
    more statements: its whole line, so the diff is that line and nothing else."""
    spots = []
    for blk in walk(node):
        if blk.type != "statement_block":
            continue
        stmts = [c for c in blk.named_children if c.type != "comment"]
        if len(stmts) < 2:
            continue
        for s in stmts:
            if s.type not in _STATEMENTS or s.start_point[0] != s.end_point[0] or not s.named_children \
                    or s.named_children[0].type in _STRINGY:  # "use strict"
                continue
            lo = b.rfind(b"\n", 0, s.start_byte) + 1
            hi = b.find(b"\n", s.end_byte)
            hi = len(b) if hi < 0 else hi + 1
            if b[lo:s.start_byte].strip() or b[s.end_byte:hi].strip():
                continue  # shares its line with other code
            spots.append((lo, hi))
    if not spots:
        return None
    lo, hi = rng.choice(spots)
    return lo, hi, ""


def return_none(b: bytes, node: Any, rng: random.Random):
    spots = [n.named_children[0] for n in walk(node) if n.type == "return_statement" and n.named_children]
    body = node.child_by_field_name("body")
    if node.type == "arrow_function" and body is not None and body.type != "statement_block":
        spots.append(body)
    spots = [v for v in spots if v.type not in ("null", "undefined") and v.type != "comment"]
    if not spots:
        return None
    v = rng.choice(spots)
    return v.start_byte, v.end_byte, "null"


_EDITS: dict[str, Callable[..., tuple[int, int, str] | None]] = {
    "flip_compare": flip_compare, "flip_bool": flip_bool, "swap_arith": swap_arith, "off_by_one": off_by_one,
    "invert_if": invert_if, "drop_statement": drop_statement, "return_none": return_none,
}


# ---------------------------------------------------------------- reading a run


def _report(output: str) -> dict[str, Any] | None:
    """The compact report after ``MARK``, else the last jest-shaped (or mocha) JSON object in the output."""
    i = output.rfind(MARK)
    if i >= 0:
        try:
            return json.JSONDecoder().raw_decode(output, i + len(MARK))[0]
        except json.JSONDecodeError:
            pass
    dec, found = json.JSONDecoder(), None
    for m in re.finditer(r"\{\s*\"", output):
        try:
            obj, _ = dec.raw_decode(output, m.start())
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and ("testResults" in obj or ("stats" in obj and "tests" in obj)):
            found = obj
    return found


def _mocha(r: dict[str, Any]) -> Outcome:
    o = Outcome()
    for t in r.get("passes") or []:
        o.passed.append(f"{_relative(str(t.get('file') or ''))}::{t.get('fullTitle', '')}")
    for t in r.get("failures") or []:
        o.failed.append(f"{_relative(str(t.get('file') or ''))}::{t.get('fullTitle', '')}")
        err = t.get("err") or {}
        msg = str(err.get("message") or "")
        if err.get("name") == "AssertionError" or "AssertionError" in str(err.get("stack", "")) or _ASSERT.search(msg):
            o.assertion = True
        o.messages += _lines(msg)[:2]
        if '"before all" hook' in str(t.get("fullTitle", "")):
            o.build_error = True
    if not o.passed and not o.failed:
        o.build_error = True
    o.messages = o.messages[:8]
    return o


def _relative(path: str) -> str:
    return re.sub(r"^(/app/|/workspace/|\./)", "", path)


def _head(msg: str) -> str:
    """A failure message before its stack: where expect and assert say what they expected."""
    return "\n".join(ln for ln in msg.splitlines()[:12] if not re.match(r"\s+at |\s*>?\s*\d*\s*\|", ln))


def _lines(msg: str) -> list[str]:
    return [ln.strip()[:200] for ln in _head(_ANSI.sub("", msg)).splitlines() if ln.strip()]


def _tail(output: str) -> list[str]:
    return [ln.strip()[:200] for ln in _ANSI.sub("", output).splitlines() if ln.strip()][-5:]


register(JsAdapter())
