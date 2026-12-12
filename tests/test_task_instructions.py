"""What a mined task's instruction is built from, and the rules that keep a task fair.

Every case here is a failure seen in real mined tasks (Dec 8 Hack Hour dry run):
a hidden test patching a private helper the instruction never named, exact strings the agent could only
guess, a bare "Address PR 127 review findings", an answer that only adds ``export``, an answer built from
lab files, tests that already failed with the person's own change.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

from conftest import T0, git

from opentrain.data import github
from opentrain.data.certify import _classify, failed_tests
from opentrain.data.history import candidates, commit_text
from opentrain.data.instruction_check import check, strip_answer, strip_narration
from opentrain.data.mine import deselect_command, exposes_only, outside_data
from opentrain.data.workspace import Verdict
from opentrain.recipes.data.interfaces import required_interfaces, required_text


def _commit(repo: Path, files: dict[str, str | bytes], msg: str, hours: int = 1) -> str:
    for rel, body in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(body, bytes):
            p.write_bytes(body)
        else:
            p.write_text(body)
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", msg, when=T0 + timedelta(hours=hours))
    return git(repo, "rev-parse", "HEAD")


# --- what the hidden tests need ------------------------------------------------------------------


def test_a_helper_the_tests_patch_by_name_is_named_in_the_instruction(repo):
    base = _commit(repo, {"store.py": "import hashlib\n\ndef artifact_id(data):\n"
                                      "    return hashlib.sha256(data.encode()).hexdigest()\n"}, "store", 1)
    ref = _commit(repo, {
        "store.py": "import hashlib\n\ndef artifact_id(data):\n    return _id_of(data.encode())\n\n"
                    "def _id_of(raw: bytes) -> str:\n    return hashlib.sha256(raw).hexdigest()\n",
        "tests/test_store.py": "import store\n\ndef test_forced(monkeypatch):\n"
                               "    monkeypatch.setattr('store._id_of', lambda raw: 'forced')\n"
                               "    assert store.artifact_id('x') == 'forced'\n"}, "serialize once", 2)
    hints = required_interfaces(str(repo), base, ref, ["tests/test_store.py"])
    assert "`store._id_of(raw: bytes)`" in hints
    assert "artifact_id" not in hints  # it existed before: nothing to tell
    assert "sha256" not in hints  # signatures only, never bodies


def test_a_helper_is_named_when_the_tests_run_from_a_subfolder(repo):
    # bandr-platform: tests in api/tests import app.routers.capture, which lives at api/app/routers/capture.py
    base = _commit(repo, {"api/app/__init__.py": "", "api/app/routers/__init__.py": "",
                          "api/app/routers/capture.py": "def collect(body):\n    return body\n"}, "capture", 1)
    ref = _commit(repo, {
        "api/app/routers/capture.py": "def collect(body):\n    reserve_budget(len(body))\n    return body\n\n"
                                      "def reserve_budget(size: int) -> None:\n    pass\n",
        "api/tests/test_capture.py": "from app.routers import capture as intake\n\ndef test_quota(monkeypatch):\n"
                                     "    monkeypatch.setattr(intake, 'reserve_budget', lambda size: None)\n"
                                     "    assert intake.collect('x') == 'x'\n"}, "daily quota", 2)
    hints = required_interfaces(str(repo), base, ref, ["api/tests/test_capture.py"])
    assert "`app.routers.capture.reserve_budget(size: int)`" in hints
    assert "collect" not in hints  # it existed before


def test_a_new_keyword_on_an_existing_function_is_named(repo):
    base = _commit(repo, {"labels.py": "def make_label(*, verdict):\n    return {'v': verdict}\n"}, "labels", 1)
    ref = _commit(repo, {
        "labels.py": "def make_label(*, verdict, source='human'):\n    return {'v': verdict, 's': source}\n",
        "tests/test_labels.py": "from labels import make_label\n\ndef test_model():\n"
                                "    assert make_label(verdict=1, source='model')['s'] == 'model'\n"}, "model", 2)
    hints = required_interfaces(str(repo), base, ref, ["tests/test_labels.py"])
    assert "labels.make_label(*, verdict, source=...) (new parameter: source)" in hints


def test_exact_text_the_answer_introduces_is_listed_but_inputs_and_old_text_are_not(repo):
    base = _commit(repo, {"report.py": "def report(n):\n    return 'old wording kept'\n"}, "report", 1)
    ref = _commit(repo, {
        "report.py": "def report(n):\n"
                     "    if n:\n"
                     "        return (f'{n} sensitive value occurrence(s) were redacted '\n"
                     "                'before analysis')\n"
                     "    return 'old wording kept'\n",
        "tests/test_report.py": "from report import report\n\ndef test_it():\n"
                                "    assert '1 sensitive value occurrence' in report(1)\n"
                                "    assert 'were redacted before analysis' in report(1)\n"
                                "    assert report(0) == 'old wording kept'\n"
                                "    assert report('order 7741') != 'order 7741 input'\n"}, "count", 2)
    text = required_text(str(repo), base, ref, ["tests/test_report.py"])
    assert "`1 sensitive value occurrence`" in text  # composed by an f-string: matched on its core
    assert "`were redacted before analysis`" in text  # split over two source lines: matched as one string
    assert "old wording kept" not in text  # the code already had it
    assert "7741" not in text  # a test input: the answer never writes it
    assert required_text(str(repo), base, ref, ["tests/test_report.py"],
                         instruction="say '1 sensitive value occurrence' and 'were redacted before analysis'") == ""


def test_a_common_word_the_new_tests_check_is_listed_even_if_used_elsewhere(repo):
    # bandits-commitb5: the answer adds "production incomplete: ...", the new test checks "incomplete", and the
    # word is in unrelated files. An older test's word ("rows") is not listed: the base already passed it.
    base = _commit(repo, {"pipeline.py": "def run(jobs):\n    return {'status': 'done', 'rows': len(jobs)}\n",
                          "cli.py": "# a report may be incomplete\n",
                          "tests/test_pipeline.py": "from pipeline import run\n\ndef test_rows():\n"
                                                    "    assert 'rows' in run([])\n"}, "pipeline", 1)
    ref = _commit(repo, {
        "pipeline.py": "def run(jobs):\n    if None in jobs:\n        return {'status': 'production incomplete: 1 job'}\n"
                       "    return {'status': 'done', 'rows': len(jobs)}\n",
        "tests/test_pipeline.py": "from pipeline import run\n\ndef test_rows():\n    assert 'rows' in run([])\n\n"
                                  "def test_missing():\n    assert 'incomplete' in run([None])['status']\n"}, "done", 2)
    text = required_text(str(repo), base, ref, ["tests/test_pipeline.py"])
    assert "`incomplete`" in text
    assert "rows" not in text


# --- the person's words, cleaned ---------------------------------------------------------------------


def test_narration_of_testing_is_dropped_and_the_request_kept():
    msg = ("Call a draft calibrated only where a label reached it\n\n"
           "Derivation now follows the labels on the traces being measured.\n\n"
           "- Adds a regression test for the held-out-only label set\n"
           "  covering both sides\n"
           "- Keeps the uncalibrated notice in its own terms\n"
           "Verified on the launch traces: 0 changes.\n")
    out = strip_narration(msg)
    assert "regression test" not in out and "covering both sides" not in out and "Verified" not in out
    assert "Keeps the uncalibrated notice" in out and out.startswith("Call a draft calibrated")


def test_an_instruction_line_that_quotes_the_answer_is_dropped(repo):
    base = git(repo, "rev-parse", "HEAD")
    ref = _commit(repo, {"app.py": "def f():\n    return compute_the_total_with_tax(1)\n"}, "tax", 2)
    text = "Make f include tax.\n    return compute_the_total_with_tax(1)\nKeep it simple."
    assert strip_answer(text, str(repo), base, ref) == "Make f include tax.\nKeep it simple."


def test_a_pr_mention_inside_a_full_description_is_kept_and_a_bare_pointer_is_not(repo):
    base = git(repo, "rev-parse", "HEAD")
    ref = _commit(repo, {"app.py": "def f():\n    return 2\n"}, "x", 2)
    long = ("Tighten check coverage to require every check, per review on #47: a turn only counts as "
            "check-confirmed if every applied check resolved it to a boolean, and the score is None whenever "
            "any turn is unresolved, as other_repo/x.py already does.")
    assert check(long, str(repo), base, ref)[1] == []
    assert check("Address PR 127 review findings", str(repo), base, ref)[1] == ["points outside the box: 'PR 127'"]


def test_commit_text_keeps_subject_and_body_together():
    msg = "Tighten check coverage to require every check, not just one; stop\ncounting unresolved turns as clean"
    assert commit_text(msg) == msg


# --- GitHub ----------------------------------------------------------------------------------------


def test_review_comments_and_bot_noise_are_cleaned():
    body = ("_🗄️ Data Integrity_ | _🟠 Major_ | _⚡ Quick win_\n\n**Match root turns by position.**\n\n"
            "If a root records an opening turn, keep it. ✅ Addressed in commit 96c9104\n\n"
            "<details><summary>Proposed fix</summary>\n\n```diff\n-a\n+b\n```\n</details>\n"
            "<!-- internal -->\n## Validation\n- 780 tests passed\n")
    out = github.clean(body)
    assert out == "**Match root turns by position.**\n\nIf a root records an opening turn, keep it."
    assert github.references("Address PR 127 review findings (re-fix of #149), see pull request 12") == [127, 149, 12]


def test_a_review_follow_up_gets_the_review_comments_it_answers(repo, monkeypatch):
    base = git(repo, "rev-parse", "HEAD")
    ref = _commit(repo, {"app.py": "def f():\n    return 2\n"}, "Address PR 127 review findings", 5)
    git(repo, "remote", "add", "origin", "git@github.com:acme/widget.git")
    before = (T0 + timedelta(hours=4)).isoformat().replace("+00:00", "Z")
    after = (T0 + timedelta(hours=6)).isoformat().replace("+00:00", "Z")
    answers = {
        "repos/acme/widget/issues/127": {"title": "Widget fixes", "pull_request": {}, "body": "the PR"},
        "repos/acme/widget/pulls/127/comments?per_page=100": [
            {"path": "app.py", "created_at": before, "body": "**Return two, not one.**"},
            {"path": "app.py", "created_at": after, "body": "made after the commit"},
            {"path": "other.py", "created_at": before, "body": "a file this commit never touched"},
            {"path": "app.py", "created_at": before, "body": "a reply", "in_reply_to_id": 1},
        ],
    }
    monkeypatch.setattr(github, "api", lambda path, state=None: answers.get(path))
    text, meta = github.context(str(repo), ref, "Address PR 127 review findings", ["app.py"])
    assert text == ('The review comments on PR #127 ("Widget fixes") that this change answers:\n'
                    "- app.py: **Return two, not one.**")
    assert meta["github"] == [{"number": 127, "kind": "PR", "used": "review comments", "comments": 1}]
    assert base


def test_a_large_pr_description_is_not_used_for_one_commit(repo, monkeypatch):
    ref = _commit(repo, {"app.py": "def f():\n    return 2\n"}, "store: serialize the corpus once", 5)
    git(repo, "remote", "add", "origin", "https://github.com/acme/widget")
    answers = {f"repos/acme/widget/commits/{ref}/pulls": [{"number": 135}],
               "repos/acme/widget/pulls/135": {"title": "Big ingest", "additions": 8000, "deletions": 600,
                                               "commits": 40, "body": "a lot of other work"}}
    monkeypatch.setattr(github, "api", lambda path, state=None: answers.get(path))
    text, meta = github.context(str(repo), ref, "store: serialize the corpus once", ["app.py"])
    assert text == "" and meta["github"][0]["used"].startswith("no (large PR")


def test_a_large_pr_named_in_the_message_is_not_used_either(repo, monkeypatch):
    """"Address PR 127 review" with no review comment on its files: the big PR's description stays out."""
    ref = _commit(repo, {"app.py": "def f():\n    return 2\n"}, "Address PR 127 review", 5)
    git(repo, "remote", "add", "origin", "https://github.com/acme/widget")
    answers = {"repos/acme/widget/issues/127": {"title": "Big ingest", "pull_request": {}, "body": "fixes the pager"},
               "repos/acme/widget/pulls/127": {"title": "Big ingest", "additions": 4000, "deletions": 500,
                                               "commits": 40, "body": "fixes the pager"}}
    monkeypatch.setattr(github, "api", lambda path, state=None: answers.get(path))
    text, meta = github.context(str(repo), ref, "Address PR 127 review", ["app.py"])
    assert text == "" and meta["github"] == [{"number": 127, "kind": "PR", "used": "no (large PR: 4500 lines, 40 commits)"}]
    answers["repos/acme/widget/pulls/127"].update(additions=40, deletions=5, commits=2)  # a small one is used
    assert github.context(str(repo), ref, "Address PR 127 review", ["app.py"])[0].startswith("PR #127: Big ingest")


def test_without_github_nothing_is_added(repo):
    ref = git(repo, "rev-parse", "HEAD")
    assert github.context(str(repo), ref, "Address PR 127 review findings", ["app.py"]) == ("", {})


def test_a_small_merged_pr_is_a_candidate_and_a_branch_merge_is_not(repo):
    git(repo, "checkout", "-q", "-b", "feature")
    _commit(repo, {"app.py": "def f():\n    return 2\n",
                   "tests/test_app.py": "from app import f\n\ndef test_f():\n    assert f() == 2\n"},
            "wip", 2)
    git(repo, "checkout", "-q", "main")
    git(repo, "merge", "-q", "--no-ff", "feature", "-m",
        "Merge pull request #7 from acme/feature\n\nReturn two from f so the counter starts right",
        when=T0 + timedelta(hours=3))
    git(repo, "checkout", "-q", "-b", "other")
    _commit(repo, {"app.py": "def f():\n    return 3\n",
                   "tests/test_app.py": "from app import f\n\ndef test_f():\n    assert f() == 3\n"}, "three", 4)
    git(repo, "checkout", "-q", "main")
    git(repo, "merge", "-q", "--no-ff", "other", "-m", "Merge branch 'other'", when=T0 + timedelta(hours=5))
    found, skipped = candidates(str(repo), limit=10)
    prs = [c for c in found if c.get("pr")]
    assert [(c["pr"], c["message"]) for c in prs] == [(7, "Return two from f so the counter starts right")]
    assert skipped["merge of a branch, not a pull request"] == 1
    assert not [c for c in candidates(str(repo), limit=10, prs=False)[0] if c.get("pr")]


# --- what the answer must be -----------------------------------------------------------------------


def _patch(path: str, removed: list[str], added: list[str]) -> str:
    body = "".join(f"-{ln}\n" for ln in removed) + "".join(f"+{ln}\n" for ln in added)
    return f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n{body}"


def test_an_answer_that_only_adds_export_is_not_real_work():
    p = _patch("web/View.tsx", ["function PairView({ pair }) {", "// old comment"],
               ["export function PairView({ pair }) {", "// SCREENSHOT CONTRACT: recorded left"])
    assert exposes_only(p) == "the answer only adds exports, imports or comments to existing code"
    p = _patch("pkg/__init__.py", ["from .a import x"], ["from .a import x, y", "__all__ = ['x', 'y']"])
    assert exposes_only(p)
    assert exposes_only(_patch("app.py", ["# one"], ["# two"])) == "the answer changes only comments and docs"


def test_real_small_fixes_are_not_mistaken_for_exports():
    assert exposes_only(_patch("app.py", [], ["continue,"])) is None
    assert exposes_only(_patch("app.py", ["a()", "b()"], ["b()", "a()"])) is None  # an order change can be the fix
    assert exposes_only(_patch("app.py", ["    call(x,"], ["    call(x, timeout,"])) is None
    assert exposes_only(_patch("app.py", ["return 1"], ["return 2"])) is None


def test_an_answer_with_a_binary_or_a_data_file_the_tests_read_cannot_be_made(repo):
    base = git(repo, "rev-parse", "HEAD")
    ref = _commit(repo, {"release/s1.gpatch": b"\x00\x01\x02binary", "app.py": "def f():\n    return 2\n",
                         "tests/test_app.py": "def test_f():\n    pass\n"}, "release", 2)
    assert outside_data(str(repo), base, ref, ("tests/test_app.py",)) == "it adds the binary file release/s1.gpatch"
    base = ref
    rows = "".join(f"{i},{i * i}\n" for i in range(80))
    ref = _commit(repo, {"data/table.csv": rows, "tests/test_table.py": "PATH = 'data/table.csv'\n"}, "table", 3)
    assert "data/table.csv" in (outside_data(str(repo), base, ref, ("tests/test_table.py",)) or "")
    base = ref
    ref = _commit(repo, {"data/small.json": '{"a": 1}\n', "tests/test_small.py": "PATH = 'data/small.json'\n"},
                  "small", 4)
    assert outside_data(str(repo), base, ref, ("tests/test_small.py",)) is None


# --- tests that could not judge --------------------------------------------------------------------


def test_no_tests_ran_is_the_machine_not_the_task():
    v = Verdict(passed=False, exit_code=5, output="1 skipped in 0.01s\n", seconds=0.1, timed_out=False)
    assert _classify(v, set()).kind == "environment"


def test_tests_already_failing_with_the_reference_are_left_out_of_grading():
    out = ("FAILED tests/test_seal.py::test_cannot_write_heldout - PermissionError: [Errno 1]\n"
           "ERROR tests/test_world.py::test_schema[observation4-schema4] - WorldModelError: needs 'emulate'\n"
           "1 failed, 1 error, 11 passed in 1.5s\n")
    failed = failed_tests(out)
    assert failed == ("tests/test_seal.py::test_cannot_write_heldout", "tests/test_world.py::test_schema[observation4-schema4]")
    cmd = deselect_command(".venv/bin/python -m pytest -q tests/test_seal.py tests/test_world.py", failed)
    assert cmd.endswith("--deselect tests/test_seal.py::test_cannot_write_heldout "
                        "--deselect 'tests/test_world.py::test_schema[observation4-schema4]'")
    assert deselect_command("npm test", failed) is None
    assert deselect_command("pytest -q", tuple(f"t.py::t{i}" for i in range(11))) is None  # the suite is broken


# --- the eval ----------------------------------------------------------------------------------------


def test_a_pr_and_a_commit_inside_it_never_both_enter_the_eval(tmp_path, repo):
    import json

    from opentrain.data.eval_pick import pick
    from opentrain.data.tasks import Controls, Store, Task, task_toml

    base = git(repo, "rev-parse", "HEAD")
    body = "def f():\n    total_with_the_new_rounding_rule = 2\n    return total_with_the_new_rounding_rule\n"
    commit = _commit(repo, {"app.py": body}, "round the total", 2)
    merge = _commit(repo, {"README.md": "docs\n"}, "the PR's last commit (docs)", 3)
    other = _commit(repo, {"util.py": "def g():\n    return 'a completely different change in util'\n"}, "g", 4)
    state = tmp_path / "state"
    for tid, ref, start, day in [("pr-7", merge, base, 3), ("commit-a", commit, base, 2), ("other", other, merge, 1)]:
        folder = tmp_path / "build" / tid
        folder.mkdir(parents=True)
        t = Task(task_id=tid, instruction="do it", repo=str(repo), base_commit=start, reference_commit=ref,
                 test_command="true", created_at=(T0 + timedelta(days=day)).isoformat())
        (folder / "task.toml").write_text(task_toml(t))
        (folder / "instruction.md").write_text("do it")
        (folder / "meta.json").write_text(json.dumps({"tier": "medium"}))
        Store(state).add(folder, Controls(True, False))
    r = pick(state, n=10, dry_run=True)
    sealed = [tid for ids in r["sealed"].values() for tid in ids]
    assert sorted(sealed) == ["other", "pr-7"]  # newest first: the PR, then the unrelated change
    assert [d["task_id"] for d in r["duplicates"]] == ["commit-a"]


def test_a_generated_bug_whose_fix_was_trained_on_never_enters_the_eval(tmp_path, repo):
    """A generated bug's answer restores code that already exists, so a session may have written it."""
    import json

    from opentrain.data.eval_pick import pick
    from opentrain.data.tasks import Controls, Store, Task, task_toml

    clean = ("def weighted_total(items):\n    total = 0\n    for price, quantity in items:\n"
             "        total += price * quantity\n    return total\n")
    commit = _commit(repo, {"cart.py": clean}, "cart", 2)
    patch = ("--- a/cart.py\n+++ b/cart.py\n@@ -4 +4 @@ def weighted_total(items):\n"
             "-        total += price * quantity\n+        total += price + quantity\n")
    state = tmp_path / "state"
    folder = tmp_path / "build" / "widget-gen-1"
    (folder / "environment").mkdir(parents=True)
    t = Task(task_id="widget-gen-1", instruction="fix it", repo=str(repo), base_commit=commit, reference_commit=commit,
             test_command="true", source_session="generated:swap-op", created_at=(T0 + timedelta(days=1)).isoformat(),
             start_patch=patch, meta={"source": "generated", "tier": "easy", "file": "cart.py", "function": "weighted_total"})
    (folder / "task.toml").write_text(task_toml(t))
    (folder / "instruction.md").write_text("fix it")
    (folder / "environment" / "start.patch").write_text(patch)
    (folder / "meta.json").write_text(json.dumps(t.meta))
    Store(state).add(folder, Controls(True, False))
    (state / "data").mkdir(parents=True)
    call = {"function": {"name": "write_file", "arguments": json.dumps({"path": "cart.py", "content": clean})}}
    row = {"messages": [{"role": "user", "content": "add a cart total"}, {"role": "assistant", "tool_calls": [call]}],
           "meta": {"session": "s1"}}
    (state / "data" / "train.jsonl").write_text(json.dumps(row) + "\n")
    r = pick(state, n=30, dry_run=True)
    assert r["sealed"]["easy"] == []
    assert [s["task_id"] for s in r["seen_in_training"]] == ["widget-gen-1"]
    (state / "data" / "train.jsonl").write_text(json.dumps({**row, "messages": row["messages"][:1]}) + "\n")
    assert pick(state, n=30, dry_run=True)["sealed"]["easy"] == ["widget-gen-1"]  # not trained on: it is sealed


# --- a hung trial cannot hold the eval ---------------------------------------------------------------


def test_the_verifier_stops_a_hung_test_itself(tmp_path):
    import subprocess

    from opentrain.data.mine import _test_sh
    from opentrain.data.tasks import Task

    t = Task(task_id="t", instruction="x", repo="/r", base_commit="a", reference_commit="b",
             test_command="python3 -c 'import time; time.sleep(60)'", timeout=61.0)
    script = _test_sh(t, [])
    assert "timeout -k 10 30" in script  # half a short cap: the score is written before Harbor stops the box
    # run the verifier for real, with a 1 s limit and /logs moved into tmp_path
    fast = script.replace("timeout -k 10 30", "timeout -k 1 1").replace("/logs/verifier", str(tmp_path / "v"))
    (tmp_path / "app").mkdir()
    (tmp_path / "test.sh").write_text(fast)
    r = subprocess.run(["bash", str(tmp_path / "test.sh")], env={"APP_DIR": str(tmp_path / "app"), "PATH": "/usr/bin:/bin:/opt/homebrew/bin"},
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 0 and (tmp_path / "v" / "reward.txt").read_text().strip() == "0"


def test_a_trial_container_past_its_limit_is_removed(tmp_path, monkeypatch):
    import subprocess

    from opentrain.evals import harbor

    job = tmp_path / "ot-1"
    job.mkdir()
    removed = []

    def fake(cmd, **kw):
        if cmd[:2] == ["docker", "ps"]:
            out = (f"aaa\tslow-trial\t{job}/tasks/t1/environment\n"
                   f"bbb\tfast-trial\t{job}/tasks/t2/environment\n"
                   f"ccc\tsomeone-else\t{tmp_path}/other/environment\n")
        elif cmd[:2] == ["docker", "inspect"]:
            out = "aaa true 2026-12-09T13:01:11.285139123Z\nbbb true 2099-01-01T00:00:00Z\n"
        else:
            removed.extend(cmd[3:])
            out = ""
        return subprocess.CompletedProcess(cmd, 0, out, "")

    monkeypatch.setattr(harbor.subprocess, "run", fake)
    assert harbor.stop_overdue_containers(job, 1800) == ["slow-trial"]
    assert removed == ["aaa"]


def test_a_signature_shows_which_arguments_are_optional_not_their_values():
    import ast

    from opentrain.recipes.data.interfaces import _signature

    tree = ast.parse("def backoff(n, base=0.5, *, retries=3, flag):\n    pass\n")
    assert _signature("net", "backoff", tree.body[0]) == "net.backoff(n, base=..., *, retries=..., flag)"


def test_the_tests_stop_before_a_short_verifier_cap():
    from types import SimpleNamespace

    from opentrain.data.mine import _test_limit

    assert [_test_limit(SimpleNamespace(timeout=t)) for t in (60, 120, 900)] == [30, 60, 840]
