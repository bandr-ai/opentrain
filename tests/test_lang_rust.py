"""The Rust adapter: functions outside test items, exact bugs, cargo test commands, libtest output read from
real runs (``tests/fixtures/lang_rust``, captured from ``cargo test`` in ``rust:1-bookworm``)."""

from __future__ import annotations

import random
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("tree_sitter_language_pack")

from opentrain.data.lang import ADAPTERS, for_file  # noqa: E402

FIX = Path(__file__).parent / "fixtures" / "lang_rust"

SRC = '''use std::collections::HashMap;

/// Clamped sum.
pub fn clamp_add(a: i32, b: i32, max: i32) -> i32 {
    let s = a + b;
    if s > max && max >= 0 {
        return max;
    }
    s
}

pub fn first_even(v: &[(i32, i32)]) -> Option<i32> {
    for x in v {
        if x.0 % 2 == 0 {
            return Some(x.1);
        }
    }
    None
}

pub fn count(words: &[&str]) -> HashMap<String, usize> {
    let mut m = HashMap::new();
    for w in words {
        *m.entry(w.to_string()).or_insert(0) += 1;
    }
    m
}

pub fn label(n: u32) -> Result<String, String> {
    if !(n < 10) { Err("big".into()) } else { Ok(format!("n{}", n + 1)) }
}

struct S { n: usize }

impl S {
    fn get(&self) -> usize { self.n }
    fn bump(&mut self) -> usize {
        self.n += 2;
        self.n
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn helper(x: i32) -> i32 { x + 1 }

    #[test]
    fn adds() {
        assert_eq!(clamp_add(1, 2, 3), helper(2));
    }
}
'''


def rust():
    a = for_file("src/lib.rs")
    assert a is ADAPTERS["rust"]
    return a


def names(src=SRC):
    return [f.name for f in rust().functions("src/lib.rs", src)]


def test_files_and_projects():
    a = rust()
    assert a.is_test("tests/inventory.rs") and a.is_test("crates/core/tests/api/main.rs")
    assert not a.is_test("src/lib.rs") and a.is_source("src/text.rs") and not a.is_source("target/debug/x.rs")
    assert a.project(["Cargo.toml", "crates/core/Cargo.toml", "crates/core/src/lib.rs"], "crates/core/src/lib.rs") \
        == "crates/core"
    assert a.inline_tests("src/lib.rs", SRC)
    assert not a.inline_tests("src/lib.rs", SRC.split("#[cfg(test)]")[0])


def test_functions_skip_test_items_and_trivial_bodies():
    assert names() == ["clamp_add", "first_even", "count", "label", "bump"]
    assert names("#[test]\nfn lone() { assert!(1 + 1 == 2); }\n") == []
    assert names("#[cfg(test)]\nfn only_in_tests(x: u8) -> u8 { if x > 1 { x } else { 0 } }\n") == []


def _bug(fn_name, modifier, seed=0):
    a = rust()
    fn = next(f for f in a.functions("src/lib.rs", SRC) if f.name == fn_name)
    new = a.mutate("src/lib.rs", SRC, fn, modifier, random.Random(seed))
    if new is None:
        return None
    assert a.parses("src/lib.rs", new)
    old_lines, new_lines = SRC.splitlines(), new.splitlines()
    changed = [(o, n) for o, n in zip(old_lines, new_lines) if o != n]
    # one exact edit inside the function, the tests untouched
    assert new.split("#[cfg(test)]")[1] == SRC.split("#[cfg(test)]")[1]
    return changed, len(old_lines) - len(new_lines)


def test_compare_bool_arith_and_literal():
    assert _bug("clamp_add", "flip_bool")[0] == [("    if s > max && max >= 0 {", "    if s > max || max >= 0 {")]
    assert _bug("clamp_add", "swap_arith")[0] == [("    let s = a + b;", "    let s = a - b;")]
    (old, new), = _bug("clamp_add", "flip_compare")[0]
    assert new in ("    if s <= max && max >= 0 {", "    if s > max && max < 0 {")
    # tuple fields (``x.0``) are not numbers: only the ``2`` and the ``0`` it is compared to can move
    for seed in range(6):
        (old, new), = _bug("first_even", "off_by_one", seed)[0]
        assert new in ("        if x.0 % 3 == 0 {", "        if x.0 % 2 == 1 {")
    assert _bug("bump", "swap_arith")[0] == [("        self.n += 2;", "        self.n -= 2;")]


def test_invert_if_and_drop_statement():
    assert _bug("clamp_add", "invert_if")[0] == [("    if s > max && max >= 0 {", "    if !(s > max && max >= 0) {")]
    assert _bug("label", "invert_if")[0][0][1] == '    if n < 10 { Err("big".into()) } else { Ok(format!("n{}", n + 1)) }'
    changed, removed = _bug("bump", "drop_statement")
    assert removed == 1
    assert _bug("clamp_add", "drop_statement") is None        # ``let`` is never dropped (it would not compile)


def test_return_none_only_for_option():
    changed, _ = _bug("first_even", "return_none")
    assert changed == [("            return Some(x.1);", "            return None;")]
    assert _bug("label", "return_none") is None
    assert _bug("count", "return_none") is None
    a = rust()
    src = "pub fn pick(v: &[i32]) -> Option<i32> {\n    let w = Some(1);\n    if v.is_empty() { None } else { Some(v[0]) }\n}\n"
    fn, = a.functions("src/lib.rs", src)
    assert a.mutate("src/lib.rs", src, fn, "return_none", random.Random(0)).splitlines()[2] == \
        "    if v.is_empty() { None } else { None }"


def test_test_command():
    a = rust()
    lib = lambda p: "" if p.endswith("src/lib.rs") else None  # noqa: E731
    assert a.test_command("", ["src/text.rs", "tests/inventory.rs"], lib) == \
        "cargo test --no-fail-fast --color never --lib --test inventory 2>&1"
    assert a.test_command("crates/core", ["crates/core/tests/api/main.rs"], lib) == \
        "cd crates/core && cargo test --no-fail-fast --color never --test api 2>&1"
    assert a.test_command("", ["src/main.rs"], lambda p: None) == "cargo test --no-fail-fast --color never --bins 2>&1"
    assert a.test_command("", ["benches/x.rs"], lib) == "cargo test --no-fail-fast --color never 2>&1"


def test_read_pass():
    o = rust().read(0, (FIX / "pass.txt").read_text())
    assert len(o.passed) == 23 and not o.failed and not o.build_error and o.parsed
    assert "src/lib.rs::text::tests::wrap_breaks_on_width" in o.passed
    assert "tests/inventory.rs::top_item_by_value" in o.passed


def test_read_assertion_failure():
    o = rust().read(101, (FIX / "assertion.txt").read_text())
    assert o.failed == ["src/lib.rs::ranges::tests::merges_overlapping_and_touching"]
    assert len(o.passed) == 22 and o.assertion and not o.build_error
    assert o.messages[0].startswith("src/lib.rs::ranges::tests::merges_overlapping_and_touching: assertion `left")


def test_read_panic_is_not_an_assertion():
    o = rust().read(101, (FIX / "panic.txt").read_text())
    assert o.failed == ["src/lib.rs::stats::tests::histogram_clamps_outliers"]
    assert not o.assertion and "index out of bounds" in o.messages[0]


def test_read_compile_error():
    o = rust().read(101, (FIX / "compile_error.txt").read_text())
    assert o.build_error and not o.failed and not o.passed and o.parsed
    assert o.messages[0] == "error[E0308]: mismatched types"


def test_read_older_formats_and_garbage():
    out = ("     Running target/debug/deps/x-123\n\nrunning 1 test\ntest t ... FAILED\n\nfailures:\n\n"
           "---- t stdout ----\nthread 't' panicked at 'assertion failed: x > 1', src/lib.rs:3:5\n\n"
           "failures:\n    t\n\ntest result: FAILED. 0 passed; 1 failed\n")
    o = rust().read(101, out)
    assert o.failed == ["t"] and o.assertion
    o = rust().read(1, "bash: cargo: command not found\n")
    assert not o.parsed and not o.failed


def test_sample_crate_is_a_history_with_tests(tmp_path):
    from opentrain.recipes.samples import rust as sample

    repo = tmp_path / "crate"
    sample.create(repo)
    log = subprocess.run(["git", "-C", str(repo), "log", "--oneline"], capture_output=True, text=True).stdout
    assert len(log.splitlines()) >= 5
    a = rust()
    files = subprocess.run(["git", "-C", str(repo), "ls-files"], capture_output=True, text=True).stdout.split()
    fns = [f.name for p in files if a.is_source(p) for f in a.functions(p, (repo / p).read_text())]
    assert 12 <= len(fns) <= 30
    assert all(a.inline_tests(p, (repo / p).read_text()) for p in files if p.startswith("src/") and p != "src/lib.rs"
               and p != "src/inventory.rs")
    assert "tests/inventory.rs" in files
