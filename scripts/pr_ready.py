"""Is a pull request ready to hand over? Run it after opening one or pushing to one:

    python scripts/pr_ready.py 268

It says whether CI passed, whether the branch still merges into main and starts from it, which other open pull
requests edit the same lines, and whether the change calls Modal, which the tests in CI only fake.
Exit code 0: ready. 1: something to fix. 2: CI is still running, so ask again when it ends.

Needs git and a signed-in `gh`. It fetches; it changes no branch and no file.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys

FIELDS = "number,title,state,isDraft,url,baseRefName,headRefOid,statusCheckRollup"
BAD = {"FAILURE", "ERROR", "CANCELLED", "TIMED_OUT", "ACTION_REQUIRED", "STARTUP_FAILURE"}
MODAL = re.compile(r"""^[+-].*(\bmodal\.\w|import modal\b|["']modal["']|modal_account|call_state|app_logs)""", re.MULTILINE)
LIVE = "OPENTRAIN_LIVE_MODAL=1 uv run --extra dev --extra modal pytest -q tests/live/test_modal_contract.py"


REF = "refs/pr-ready/"
"""Where the bases are fetched to: refs of its own, so no branch of the clone moves."""


def run(*args: str, ok: tuple[int, ...] = (0,)) -> subprocess.CompletedProcess:
    p = subprocess.run(args, capture_output=True, text=True)
    if p.returncode not in ok:
        sys.exit(f"{' '.join(args[:4])} failed: {p.stderr.strip()[-500:]}")
    return p


def clash(ours: str, theirs: str) -> list[str]:
    """The files that conflict when two commits are merged; nothing is checked out or written to a branch."""
    p = run("git", "merge-tree", "--write-tree", "--name-only", "--no-messages", ours, theirs, ok=(0, 1))
    return p.stdout.split("\n\n")[0].splitlines()[1:] if p.returncode else []


def checks(rollup: list[dict]) -> tuple[list[str], list[str]]:
    """The names of the checks that failed and of those still running, by the latest run of each."""
    failed, running = [], []
    order = sorted(rollup, key=lambda c: (not (c.get("conclusion") or c.get("state")), c.get("startedAt") or ""))
    latest = {c.get("name") or c.get("context") or "?": c for c in order}  # one with no result yet is the newest
    for name, c in latest.items():
        result = (c.get("conclusion") or c.get("state") or "").upper()
        if result in BAD:
            failed.append(name)
        elif not result or result in ("PENDING", "EXPECTED"):
            running.append(name)
    return failed, running


def report(pr: dict, others: list[dict], base_merged: bool, diff: str) -> tuple[int, list[str]]:
    head, fix, lines = pr["headRefOid"], [], []
    if pr["baseRefName"] != "main" and base_merged:
        fix.append(f"its base {pr['baseRefName']} is already merged: point it at main (gh pr edit --base main)")
    base = "main" if base_merged else pr["baseRefName"]
    if files := clash(REF + base, head):
        fix.append(f"it conflicts with {base} in {', '.join(files)}")
    failed, running = checks(pr["statusCheckRollup"])
    if failed:
        fix.append(f"CI failed: {', '.join(failed)}")
    if not pr["statusCheckRollup"]:
        running = ["no check has started"]
    for o in others:
        if o["number"] != pr["number"] and (files := [f for f in clash(head, o["headRefOid"]) if f != "CHANGELOG.md"]):
            lines.append(f"clashes with #{o['number']} ({o['title']}) in {', '.join(files)}: read it, say so in both, "
                         "and agree which merges first")
    if pr.get("isDraft"):
        lines.append("it is a draft")
    if MODAL.search(diff):
        lines.append(f"touches Modal calls, which CI only fakes: run `{LIVE}` (CPU only, a few cents) and put the "
                     "result in the description")
    out = [f"FIX: {x}" for x in fix] + ([f"WAIT: CI is still running ({', '.join(running)})"] if running else [])
    out += [f"NOTE: {x}" for x in lines]
    return (1 if fix else 2 if running else 0), out


def main(argv: list[str]) -> int:
    if len(argv) != 1 or not argv[0].lstrip("#").isdigit():
        print(__doc__)
        return 1
    pr = json.loads(run("gh", "pr", "view", argv[0].lstrip("#"), "--json", FIELDS).stdout)
    if pr["state"] != "OPEN":
        print(f"#{pr['number']} is {pr['state'].lower()}: new work needs a new pull request")
        return 1
    others = json.loads(run("gh", "pr", "list", "--state", "open", "--limit", "100", "--json",
                            "number,title,headRefName,headRefOid").stdout)
    base = pr["baseRefName"]
    merged = base != "main" and all(o["headRefName"] != base for o in others) and run("gh", "pr", "list", "--state", "merged", "--head", base, "--json", "number",
                                    "--jq", "length").stdout.strip() != "0"
    bases = ["main"] if merged or base == "main" else ["main", base]
    # from the pull request's own repository: in a clone of a fork, origin is another one
    run("git", "fetch", "-q", pr["url"].rsplit("/pull/", 1)[0], *(f"+refs/heads/{b}:{REF}{b}" for b in bases),
        *(f"refs/pull/{n}/head" for n in {pr["number"], *(o["number"] for o in others)}))
    diff = run("git", "diff", f"{REF}{'main' if merged else base}...{pr['headRefOid']}", "--", "src").stdout
    code, lines = report(pr, others, merged, diff)
    print(f"#{pr['number']} {pr['title']}: {('ready', 'not ready', 'not ready yet')[code]}", *lines, sep="\n")
    return code


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
