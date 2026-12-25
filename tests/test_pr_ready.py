"""scripts/pr_ready.py: what it says of a pull request."""

import importlib.util
import subprocess
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("pr_ready", Path(__file__).parent.parent / "scripts" / "pr_ready.py")
pr_ready = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pr_ready)


def _check(result, at="1", name="test"):
    return {"name": name, "conclusion": result, "startedAt": at}


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """main has a.py and b.py; ``commit(text, file)`` is a branch's commit on top of main's first one."""
    monkeypatch.chdir(tmp_path)

    def git(*a):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True,
                              capture_output=True, text=True).stdout.strip()

    git("init", "-q", "-b", "main")
    for f in ("a.py", "b.py"):
        Path(f).write_text("one\n")
    git("add", ".")
    git("commit", "-qm", "first")
    first = git("rev-parse", "HEAD")

    def commit(text, file="a.py", ref=None):
        git("checkout", "-q", "--detach", first)
        Path(file).write_text(text)
        git("commit", "-qam", text)
        if ref:
            git("update-ref", pr_ready.REF + ref, "HEAD")
        return git("rev-parse", "HEAD")

    git("update-ref", pr_ready.REF + "main", first)
    return commit


def _pr(head, number=1, base="main", rollup=(_check("SUCCESS"),)):
    return {"number": number, "title": f"PR {number}", "baseRefName": base, "headRefOid": head,
            "statusCheckRollup": list(rollup)}


def test_a_green_pr_that_merges_is_ready(repo):
    assert pr_ready.report(_pr(repo("two\n")), [], False, "") == (0, [])


def test_the_latest_run_of_a_check_counts():
    assert pr_ready.checks([_check("SUCCESS", "2"), _check("FAILURE", "1")]) == ([], [])
    assert pr_ready.checks([_check("SUCCESS", "1"), _check("FAILURE", "2")]) == (["test"], [])
    assert pr_ready.checks([_check("", "2", "web"), _check("SKIPPED")]) == ([], ["web"])
    assert pr_ready.checks([_check("", "0001-01-01T00:00:00Z"), _check("SUCCESS")]) == ([], ["test"]), "queued again"


def test_red_running_or_no_ci_is_not_ready(repo):
    head = repo("two\n")
    assert pr_ready.report(_pr(head, rollup=[_check("FAILURE")]), [], False, "")[0] == 1
    assert pr_ready.report(_pr(head, rollup=[_check("")]), [], False, "")[0] == 2
    assert pr_ready.report(_pr(head, rollup=[]), [], False, "")[0] == 2


def test_a_conflict_with_main_and_a_merged_base_are_to_fix(repo):
    head = repo("two\n")
    repo("three\n", ref="main")
    code, lines = pr_ready.report(_pr(head, base="feat/old"), [], True, "")
    assert code == 1 and "point it at main" in lines[0] and "conflicts with main in a.py" in lines[1]


def test_open_prs_that_edit_the_same_lines_are_named(repo):
    others = [_pr(repo("three\n"), 2), _pr(repo("three\n", "b.py"), 3)]
    code, lines = pr_ready.report(_pr(repo("two\n")), others, False, "")
    assert code == 0 and len(lines) == 1 and "clashes with #2 (PR 2) in a.py" in lines[0]


@pytest.mark.parametrize("line, touches", [("+    vol = modal.Volume.from_name(V)", True), ('+    [py, "-m", "modal"]', True),
                                           ("     vol = modal.Volume.from_name(V)", False), ("+    x = 1", False)])
def test_a_change_to_modal_calls_asks_for_the_live_test(repo, line, touches):
    _, lines = pr_ready.report(_pr(repo("two\n")), [], False, f"@@ -1 +1 @@\n{line}\n")
    assert ("test_modal_contract" in "".join(lines)) is touches
