"""The Java adapter: methods worth a bug, exact bugs, Maven/Gradle test commands, JUnit XML read from real
runs (``tests/fixtures/lang_java``, captured from ``mvn -o test`` in ``maven:3.9-eclipse-temurin-21``)."""

from __future__ import annotations

import random
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("tree_sitter_language_pack")

from opentrain.data import envs  # noqa: E402
from opentrain.data.lang import ADAPTERS, for_file  # noqa: E402

FIX = Path(__file__).parent / "fixtures" / "lang_java"
PATH = "src/main/java/com/x/Shop.java"

SRC = '''package com.x;

import java.util.List;

public class Shop {
    private int count;
    private String name;

    public Shop(String name) {
        this.name = name;
    }

    public int getCount() {
        return count;
    }

    public void setName(String name) {
        this.name = name;
    }

    public abstract static class Base {
        abstract int size();
    }

    /** Clamped sum. */
    @Deprecated
    public static int clampAdd(int a, int b, int max) {
        int s = a + b;
        if (s > max && max >= 0) {
            return max;
        }
        return s;
    }

    public String label(List<String> parts, long limit) {
        if (!parts.isEmpty()) {
            count += 2;
            parts.forEach(p -> System.out.println(p));
            return "n:" + parts.get(0);
        }
        Runnable r = () -> { return; };
        return name + limit * 10L;
    }

    public int total(int[] xs) {
        int t = 0;
        for (int i = 0; i < xs.length; i++) {
            t += xs[i];
        }
        return t;
    }
}
'''


def java():
    a = for_file("A.java")
    assert a is ADAPTERS["java"]
    return a


def fns(src=SRC):
    return {f.name: f for f in java().functions(PATH, src)}


def test_files():
    a = java()
    assert a.is_test("src/test/java/com/x/ShopTest.java") and a.is_test("app/src/test/java/Helper.java")
    assert a.is_test("ShopTests.java") and a.is_test("ShopIT.java")
    assert not a.is_test(PATH) and a.is_source(PATH) and not a.is_source("target/generated/A.java")
    assert a.project(["pom.xml", "svc/build.gradle.kts", "svc/src/main/java/A.java"], "svc/src/main/java/A.java") == "svc"


def test_functions_skip_getters_setters_and_abstract():
    assert list(fns()) == ["clampAdd", "label", "total"]


def _bug(name, modifier, seed=0):
    a = java()
    new = a.mutate(PATH, SRC, fns()[name], modifier, random.Random(seed))
    if new is None:
        return None
    assert a.parses(PATH, new)
    return [(o, n) for o, n in zip(SRC.splitlines(), new.splitlines()) if o != n], \
        len(SRC.splitlines()) - len(new.splitlines())


def test_operators_and_literals():
    assert _bug("clampAdd", "flip_bool")[0] == [("        if (s > max && max >= 0) {", "        if (s > max || max >= 0) {")]
    assert _bug("clampAdd", "swap_arith")[0] == [("        int s = a + b;", "        int s = a - b;")]
    (_, new), = _bug("clampAdd", "flip_compare")[0]
    assert new in ("        if (s <= max && max >= 0) {", "        if (s > max && max < 0) {")
    # ``"n:" + x`` concatenates a string: never ``-``
    for seed in range(8):
        (old, new), = _bug("label", "swap_arith", seed)[0]
        assert "\"n:\" -" not in new
    for seed in range(8):
        (old, new), = _bug("label", "off_by_one", seed)[0]
        assert new in ("            count += 3;", "            return \"n:\" + parts.get(1);",
                       "        return name + limit * 11L;")


def test_invert_if_drop_and_return_null():
    assert _bug("label", "invert_if")[0] == [("        if (!parts.isEmpty()) {", "        if (parts.isEmpty()) {")]
    assert _bug("clampAdd", "invert_if")[0] == [("        if (s > max && max >= 0) {", "        if (!(s > max && max >= 0)) {")]
    changed, removed = _bug("total", "drop_statement")
    assert removed == 1 and changed[0][0] == "            t += xs[i];"
    assert _bug("clampAdd", "drop_statement") is None   # declarations stay
    # ``null`` only where the declared type can hold it, and not in the lambda
    for seed in range(6):
        (old, new), = _bug("label", "return_none", seed)[0]
        assert new in ("            return null;", "        return null;")
    assert _bug("total", "return_none") is None and _bug("clampAdd", "return_none") is None


def test_test_command_maven_and_gradle():
    a = java()
    tests = ["src/test/java/com/x/ShopTest.java", "src/test/java/com/x/CartTest.java"]
    mvn = a.test_command("", tests, lambda p: "" if p == "pom.xml" else None)
    assert mvn.startswith("rm -rf target/surefire-reports; mvn -q -B -o test -Dtest=ShopTest,CartTest "
                          "-DfailIfNoTests=false -Dsurefire.failIfNoSpecifiedTests=false")
    assert "code=$?; cat target/surefire-reports/TEST-*.xml" in mvn and mvn.endswith("exit $code")
    gr = a.test_command("svc", ["svc/" + t for t in tests], lambda p: "" if p == "svc/build.gradle.kts" else None)
    assert gr.startswith("cd svc && { rm -rf build/test-results/test; gradle --no-daemon -q --offline test "
                         "--tests ShopTest --tests CartTest")
    assert "cat build/test-results/test/TEST-*.xml" in gr and gr.endswith("exit $code; }")


def test_command_keeps_the_runner_exit_code(tmp_path):
    cmd = java().test_command("", ["src/test/java/ATest.java"], lambda p: "" if p == "pom.xml" else None)
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "mvn").write_text("#!/bin/sh\nmkdir -p target/surefire-reports\n"
                              "printf '<testsuite>\\n<properties>\\n<property name=\"a\" value=\"b\"/>\\n</properties>\\n"
                              "<testcase name=\"t\" classname=\"A\"/>\\n</testsuite>\\n' > target/surefire-reports/TEST-A.xml\n"
                              "exit 3\n")
    (fake / "mvn").chmod(0o755)
    p = subprocess.run(["bash", "-c", cmd], cwd=tmp_path, capture_output=True, text=True,
                       env={"PATH": f"{fake}:/usr/bin:/bin"})
    assert p.returncode == 3
    assert "<property " not in p.stdout and '<testcase name="t" classname="A"/>' in p.stdout


def test_read_pass():
    o = java().read(0, (FIX / "pass.txt").read_text())
    assert len(o.passed) == 11 and not o.failed and not o.build_error and o.parsed
    assert "com.example.shelf.MoneyTest::splitsFairly" in o.passed


def test_read_assertion_failure():
    o = java().read(1, (FIX / "assertion.txt").read_text())
    assert o.failed == ["com.example.shelf.MoneyTest::splitsFairly"] and len(o.passed) == 10
    assert o.assertion and not o.build_error
    assert o.messages == ["com.example.shelf.MoneyTest::splitsFairly: AssertionFailedError: array contents differ "
                          "at index [1], expected: <33> but was: <34>"]


def test_read_exception_is_not_an_assertion():
    o = java().read(1, (FIX / "exception.txt").read_text())
    assert o.failed and not o.assertion
    assert all(f.startswith("com.example.shelf.LibraryTest::") for f in o.failed)
    assert "NullPointerException" in o.messages[0]


def test_read_compile_error():
    o = java().read(1, (FIX / "compile_error.txt").read_text())
    assert o.build_error and not o.failed and not o.passed and o.parsed
    assert o.messages[0].endswith("Money.java:[50,29] incompatible types: long cannot be converted to java.lang.String")


def test_read_unreadable():
    o = java().read(1, "bash: mvn: command not found\n")
    assert not o.parsed and not o.failed and not o.build_error


def _repo(tmp_path, files):
    repo = tmp_path / "r"
    repo.mkdir(parents=True)
    for name, body in files.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(body)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"], cwd=repo, check=True)
    return repo


def test_envs_detects_maven_and_gradle(tmp_path):
    tc = envs.detect(_repo(tmp_path, {"pom.xml": "<project/>", "src/main/java/A.java": "class A {}"}), "HEAD")
    assert (tc.kind, tc.manager, tc.base_image, tc.manifests) == ("java", "maven", "maven:3.9-eclipse-temurin-21",
                                                                 ["pom.xml"])
    assert "dependency:go-offline" in tc.deps[0] and tc.project[0].startswith("mvn -q -B test ")
    tc = envs.detect(_repo(tmp_path / "g", {"build.gradle.kts": "", "settings.gradle.kts": ""}), "HEAD")
    assert (tc.kind, tc.manager) == ("java", "gradle") and "testClasses" in tc.project[0]
    assert tc.manifests == ["build.gradle.kts", "settings.gradle.kts"]


def test_sample_library_is_a_history_with_tests(tmp_path):
    from opentrain.recipes.samples import java as sample

    repo = tmp_path / "lib"
    sample.create(repo)
    log = subprocess.run(["git", "-C", str(repo), "log", "--oneline"], capture_output=True, text=True).stdout
    assert len(log.splitlines()) >= 5
    a = java()
    files = subprocess.run(["git", "-C", str(repo), "ls-files"], capture_output=True, text=True).stdout.split()
    names = [f.name for p in files if a.is_source(p) for f in a.functions(p, (repo / p).read_text())]
    assert 12 <= len(names) <= 30
    assert sum(a.is_test(p) for p in files) == 5
