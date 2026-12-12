"""The JavaScript/TypeScript adapter: functions, each bug kind, the test command, and reading real runs
(``fixtures/lang_js``: vitest and jest output captured in node:22-bookworm)."""

from __future__ import annotations

import json
import random
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("tree_sitter_language_pack")

from opentrain.data.lang import ADAPTERS, for_file  # noqa: E402
from opentrain.data.lang.js import MARK, REPORT, JsAdapter, runner_of  # noqa: E402

FIX = Path(__file__).parent / "fixtures" / "lang_js"
JS = JsAdapter()

SRC = """export function score(a: number, b?: string): number {
  let total = a + 1;
  if (a === 2 && b) {
    return 0;
  }
  total *= 3;
  log(total);
  return total < 4 ? -1 : total;
}

export const trim = (s: string) => s.trim();
const same = (s) => s;
const one = () => { return 1; };

class Box {
  constructor(x) { this.x = x; }
  grow(by) { return this.x + by; }
  get size() { return 1; }
}

const handlers = {
  dec(x) { return x - 1; },
  half: function (z) { return z / 2; },
};
"""


def fn(name: str, src: str = SRC, path: str = "src/a.ts"):
    return next(f for f in JS.functions(path, src) if f.name == name)


def diff(before: str, after: str) -> tuple[list[str], list[str]]:
    a, b = before.splitlines(), after.splitlines()
    return [ln for ln in a if ln not in b], [ln for ln in b if ln not in a]


def test_registered_and_files():
    assert for_file("src/x.tsx") is ADAPTERS["js"]
    assert for_file("lib/y.cjs") is ADAPTERS["js"]
    for t in ("src/a.test.ts", "src/a.spec.jsx", "src/__tests__/a.js", "test/a.js", "pkg/tests/util.mjs"):
        assert JS.is_test(t), t
    assert not JS.is_test("src/testing.ts") and not JS.is_test("src/contest/a.ts")
    assert JS.is_source("src/money.ts") and not JS.is_source("src/money.test.ts")
    assert not JS.is_source("node_modules/x/index.js") and not JS.is_source("dist/a.js")
    assert not JS.is_source("types/a.d.ts") and not JS.is_source("vitest.config.ts")
    assert JS.parser("a.tsx") is not None and JS.parses("a.tsx", "const A = () => <div>{1}</div>;\n")
    assert not JS.parses("a.ts", "function f( {\n")


def test_functions_kinds_and_trivial_bodies():
    names = [f.name for f in JS.functions("src/a.ts", SRC)]
    assert names == ["score", "trim", "grow", "dec", "half"]   # not same/one/size (trivial) nor the constructor
    f = fn("score")
    assert SRC.encode()[f.start:f.end].decode().startswith("function score")
    js = "function a(x) {\n  const y = x * 2;\n  return y;\n}\nmodule.exports.b = function (q) { return q + 1; };\n"
    assert [f.name for f in JS.functions("a.js", js)] == ["a", "b"]


@pytest.mark.parametrize("modifier,gone,added", [
    ("flip_compare", "  return total < 4 ? -1 : total;", "  return total >= 4 ? -1 : total;"),
    ("flip_bool", "  if (a === 2 && b) {", "  if (a === 2 || b) {"),
    ("invert_if", "  if (a === 2 && b) {", "  if (!(a === 2 && b)) {"),
])
def test_one_place_modifiers(modifier, gone, added):
    out = JS.mutate("src/a.ts", SRC, fn("score"), modifier, random.Random(0))
    assert out and diff(SRC, out) == ([gone], [added])


def test_flip_compare_strict_equality():
    src = "function f(a) {\n  if (a === 1) {\n    return 2;\n  }\n  return 3;\n}\n"
    out = JS.mutate("a.js", src, fn("f", src, "a.js"), "flip_compare", random.Random(0))
    assert "a !== 1" in out


def test_swap_arith_and_off_by_one():
    seen_arith, seen_num = set(), set()
    for seed in range(20):
        a = JS.mutate("src/a.ts", SRC, fn("score"), "swap_arith", random.Random(seed))
        n = JS.mutate("src/a.ts", SRC, fn("score"), "off_by_one", random.Random(seed))
        seen_arith.add(tuple(diff(SRC, a)[1]))
        seen_num.add(tuple(diff(SRC, n)[1]))
    assert seen_arith == {("  let total = a - 1;",)}       # ``*=`` is not a binary expression
    assert ("  let total = a + 2;",) in seen_num and ("  return total < 5 ? -1 : total;",) in seen_num
    assert ("    return 1;",) in seen_num
    s = 'function f(n) {\n  const x = "a" + n;\n  return x;\n}\n'
    assert JS.mutate("a.js", s, fn("f", s, "a.js"), "swap_arith", random.Random(0)) is None   # string joins


def test_drop_statement_removes_one_line_never_a_return_or_declaration():
    seen = set()
    for seed in range(20):
        out = JS.mutate("src/a.ts", SRC, fn("score"), "drop_statement", random.Random(seed))
        gone, added = diff(SRC, out)
        assert not added and len(out.splitlines()) == len(SRC.splitlines()) - 1
        seen.add(gone[0])
    assert seen == {"  total *= 3;", "  log(total);"}
    single = "function f(x) {\n  x.y = 1;\n}\n"
    assert JS.mutate("a.js", single + "function g(x) {\n  x.y = 1;\n  return x;\n}\n",
                     fn("g", single + "function g(x) {\n  x.y = 1;\n  return x;\n}\n", "a.js"),
                     "drop_statement", random.Random(0)).count("x.y = 1;") == 1


def test_return_none_and_arrow_bodies():
    out = JS.mutate("src/a.ts", SRC, fn("score"), "return_none", random.Random(1))
    assert "return null;" in out and out.count("null") == 1
    out = JS.mutate("src/a.ts", SRC, fn("trim"), "return_none", random.Random(0))
    assert "export const trim = (s: string) => null;" in out


def test_edits_stay_inside_the_function():
    f = fn("dec")
    for m in ("flip_compare", "flip_bool", "swap_arith", "off_by_one", "invert_if", "drop_statement", "return_none"):
        for seed in range(5):
            out = JS.mutate("src/a.ts", SRC, f, m, random.Random(seed))
            if out is None:
                continue
            b, o = SRC.encode(), out.encode()
            assert b[:f.start] == o[:f.start] and b[f.end:] == o[len(o) - (len(b) - f.end):], (m, out)
            assert JS.parses("src/a.ts", out)
    assert JS.mutate("src/a.ts", SRC, f, "flip_bool", random.Random(0)) is None


def test_test_command_vitest_jest_and_monorepo():
    files = {"package.json": json.dumps({"devDependencies": {"vitest": "^3"}, "scripts": {"test": "vitest"}}),
             "apps/api/package.json": json.dumps({"devDependencies": {"ts-jest": "29"}}),
             "apps/web/package.json": json.dumps({"scripts": {"test": "mocha"}}),
             "apps/old/package.json": "{}", "apps/old/jest.config.js": "module.exports = {}"}
    read = files.get
    assert runner_of("", read) == "vitest" and runner_of("apps/api", read) == "jest"
    assert runner_of("apps/web", read) == "mocha" and runner_of("apps/old", read) == "jest"
    cmd = JS.test_command("", ["test/a b.test.ts", "test/c.test.ts"], read)
    assert cmd.startswith("(rm -f " + REPORT)
    assert f"npx --no -- vitest run --reporter=json --outputFile={REPORT} 'test/a b.test.ts' test/c.test.ts" in cmd
    assert "npm test" not in cmd and cmd.endswith("exit $code)")
    cmd = JS.test_command("apps/api", ["apps/api/src/x.test.ts"], read)
    assert cmd.startswith("cd apps/api && (")
    assert f"npx --no -- jest --ci --watchAll=false --json --outputFile={REPORT} --runTestsByPath src/x.test.ts" in cmd
    assert "node -e" in cmd and cmd.rstrip(")").endswith("apps/api; exit $code")


def test_test_command_runs_and_keeps_the_exit_code(tmp_path):
    """The command's shell (without a runner): the exit code survives and the report is printed."""
    cmd = JS.test_command("", ["a.test.js"], lambda p: '{"devDependencies": {"vitest": "3"}}' if p == "package.json"
                          else None)
    fake = cmd.replace("npx --no -- vitest run", f"sh -c 'cp {FIX / 'vitest_assert.raw.json'} {REPORT}; exit 1' --")
    try:
        p = subprocess.run(["bash", "-c", fake], capture_output=True, text=True, cwd=tmp_path, timeout=60)
    except FileNotFoundError:
        pytest.skip("no bash")
    if "node: command not found" in p.stderr or "node: not found" in p.stderr:
        pytest.skip("no node")
    assert p.returncode == 1 and MARK in p.stdout
    o = JS.read(p.returncode, p.stdout)
    assert len(o.failed) == 3 and o.assertion


def test_read_vitest_runs():
    o = JS.read(0, (FIX / "vitest_pass.txt").read_text())
    assert not o.failed and len(o.passed) == 25 and not o.build_error and o.parsed
    assert "test/money.test.ts::parseAmount reads negative amounts" in o.passed
    o = JS.read(1, (FIX / "vitest_assert.txt").read_text())
    assert o.failed == ["test/money.test.ts::parseAmount reads plain and decorated amounts",
                        "test/money.test.ts::parseAmount reads negative amounts",
                        "test/money.test.ts::parseAmount reads a one-digit fraction as tenths"]
    assert o.assertion and not o.build_error and len(o.passed) == 22
    assert o.messages[0] == "AssertionError: expected 1166 to be 1234 // Object.is equality"
    o = JS.read(1, (FIX / "vitest_throw.txt").read_text())
    assert len(o.failed) == 2 and not o.assertion and not o.build_error
    assert o.messages[0].startswith("TypeError: Cannot read properties of null")
    o = JS.read(1, (FIX / "vitest_syntax.txt").read_text())
    assert o.build_error and not o.failed and not o.assertion
    assert any("Expected" in m for m in o.messages)   # esbuild's message, not an expectation: not an assertion


def test_read_jest_runs():
    o = JS.read(0, (FIX / "jest_pass.txt").read_text())
    assert len(o.passed) == 5 and not o.failed and not o.build_error
    assert o.passed[0] == "packages/core/__tests__/calc.test.js::clamp keeps values in range"
    o = JS.read(1, (FIX / "jest_assert.txt").read_text())
    assert len(o.failed) == 3 and o.assertion and not o.build_error
    assert o.messages[:3] == ["Error: expect(received).toBe(expected) // Object.is equality", "Expected: 5",
                              "Received: 0"]
    o = JS.read(1, (FIX / "jest_throw.txt").read_text())
    assert o.failed == ["packages/core/__tests__/calc.test.js::average averages numbers"] and not o.assertion
    o = JS.read(1, (FIX / "jest_syntax.txt").read_text())
    assert o.build_error and not o.failed and any("SyntaxError" in m for m in o.messages)


def test_read_raw_reports_in_noise():
    """Without the compact line: the runner's own JSON, anywhere in the output, absolute paths made relative."""
    for name, fails in (("vitest_assert", 3), ("jest_assert", 3)):
        raw = (FIX / f"{name}.raw.json").read_text()
        o = JS.read(1, "npm warn something {not json}\n" + raw + "\nDone in 2s {\"a\": 1}\n")
        assert len(o.failed) == fails and o.assertion and o.parsed
        assert not o.failed[0].startswith("/")
    o = JS.read(1, "x\n" + (FIX / "jest_syntax.raw.json").read_text())
    assert o.build_error and not o.failed
    o = JS.read(1, (FIX / "vitest_syntax.raw.json").read_text())
    assert o.build_error and len(o.passed) == 12


def test_read_unreadable_and_empty():
    o = JS.read(127, "sh: 1: npx: not found\n@@OT-JSON-MISSING\n")
    assert not o.parsed and o.build_error and o.messages[-1] == "@@OT-JSON-MISSING"
    o = JS.read(1, MARK + json.dumps({"numTotalTests": 0, "testResults": []}))
    assert o.parsed and o.build_error


def test_read_mocha():
    report = {"stats": {"tests": 2}, "tests": [], "passes": [{"fullTitle": "a works", "file": "/app/test/a.js"}],
              "failures": [{"fullTitle": "a fails", "file": "/app/test/a.js",
                            "err": {"name": "AssertionError", "message": "expected 1 to equal 2"}}]}
    o = JS.read(1, "console noise\n" + json.dumps(report, indent=2))
    assert o.passed == ["test/a.js::a works"] and o.failed == ["test/a.js::a fails"] and o.assertion


def test_sample_repo_history(tmp_path):
    from opentrain.recipes.samples.js import FILES, FIXES, create

    repo = tmp_path / "sample"
    create(repo)
    log = subprocess.run(["git", "-C", str(repo), "log", "--format=%s"], capture_output=True, text=True).stdout
    assert len(log.splitlines()) == 4 + len(FIXES)
    assert all((repo / f).read_text() == body for f, body in FILES.items())
    assert (repo / "package-lock.json").exists() and runner_of("", lambda p: (repo / p).read_text()) == "vitest"
    fns = [f.name for p in FILES if JS.is_source(p) for f in JS.functions(p, FILES[p])]
    assert 20 <= len(fns) <= 30 and len(set(fns)) == len(fns)
    show = subprocess.run(["git", "-C", str(repo), "show", "--stat", "--format=", "HEAD~1"], capture_output=True,
                          text=True).stdout
    assert "src/csv.ts" in show and "test/csv.test.ts" in show   # a fix: one function and its test
