"""Tasks from a repo's own history (recipe ``data/history``): the commits that changed code and tests.

Sessions are the best tasks (the person's own words), but few sessions end in a committed change
with tests, so a laptop yields a handful. The repos those sessions worked in hold many more such
changes. A commit that touched both code and its tests becomes a task the same way a session does:
the repo at the commit's parent is the environment, the commit's message is the instruction, its
test files are the verifier and the rest of its diff is the reference answer. Each one is built and
certified by :mod:`opentrain.data.mine` (reference passes, doing nothing fails), so nothing is accepted on
trust, and the held-out split keeps the newest of them away from training.

The instruction is built from people's words only, never a model's, in this order:

1. the whole commit message (subject and body), without leaks (hashes, links, "fixes #12"), lines narrating
   how it was tested, and any line that quotes the answer's code;
2. what GitHub holds for it (:mod:`opentrain.data.github`): the review comments a "address PR 127 review"
   commit answers, the description of a PR or issue it names, or of the small PR it shipped in;
3. the person's own request from the coding session that made the change, when one is linked
   (:func:`link_session_instruction`): it replaces all of the above (the commit message was written for
   reviewers; the request is what the person asked an agent to do), unless it only makes sense with the chat
   before it ("no so why was it slow?"); ``instruction_source`` in task.toml says which one a task has;
4. what the hidden tests need that no description says (:mod:`opentrain.recipes.data.interfaces`): the new
   names they call or patch, and the exact text they check.

A merged pull request small enough to be a short task is a task too: the PR's description is its
instruction, its first parent the starting code and the merge the answer. Merges of plain branches are
skipped (their commits are mined one by one). A model rewrite (``rewrite_with``) stays available but off.
"""

from __future__ import annotations

import re
import subprocess
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from opentrain.data.bench.gitstate import TEST_FILE, RepoState
from opentrain.data.bench.yield_ import Verdict
from opentrain.data.mine import MineError, mine_one
from opentrain.data.sessions.model import Session

DOCS = re.compile(r"(\.(md|mdx|rst|txt|png|jpe?g|gif|svg|lock)$|(^|/)(docs?|LICENSE|CHANGELOG)\b)", re.IGNORECASE)
MIN_WORDS = 4
MAX_LINES = 150
"""A short task: the answer (code, tests and docs left out) changes at most this many lines. Short tasks
are the ones a model can finish in one sitting, so a before/after score on them can move."""
MAX_FILES = 5
"""...in at most this many code files."""
MAX_TEST_LINES = 1500


def _git(repo: str, *args: str) -> str:
    r = subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else ""


def candidates(repo: str, *, author: str | None = None, since: str | None = None,
               limit: int = 40, judge: bool = False, max_lines: int = MAX_LINES,
               max_files: int = MAX_FILES, skip: dict[str, str] | None = None,
               prs: bool = True) -> tuple[list[dict[str, Any]], Counter]:
    """Commits that could become tasks, newest first, and why the others could not.

    Size is the answer's size: lines changed in code files (tests and docs left out), at most
    ``max_lines`` in at most ``max_files`` files. With ``judge``, a commit that changed code but no
    tests is a candidate too, verified by a judge (``opentrain.evals.judge``) instead of tests. ``skip`` maps
    commits (first 12 characters) already decided to why ("already a task"): they are counted, and do
    not use up ``limit``, so mining again reaches further back in the history. With ``prs``, merged pull
    requests that fit the same limits follow the commits (:func:`_pr_candidates`)."""
    args = ["log", "--no-merges", "--format=%x1e%H%x1f%P%x1f%aI%x1f%B%x1f", "--numstat"]
    if author:
        args.append(f"--author={author}")
    if since:
        args.append(f"--since={since}")
    out: list[dict[str, Any]] = []
    skipped: Counter = Counter()
    for chunk in _git(repo, *args).split("\x1e"):
        if not chunk.strip():
            continue
        sha, parents, when, message, stat = (chunk.split("\x1f") + [""] * 5)[:5]
        if not parents.strip():
            skipped["first commit"] += 1
            continue
        if skip and sha[:12] in skip:
            skipped[skip[sha[:12]]] += 1
            continue
        files, sizes = [], {}
        for row in stat.strip().splitlines():
            parts = row.split("\t")
            if len(parts) == 3:
                files.append(parts[2])
                sizes[parts[2]] = sum(int(x) for x in parts[:2] if x.isdigit())
        tests = [f for f in files if TEST_FILE.search(f)]
        code = [f for f in files if f not in tests and not DOCS.search(f)]
        lines = sum(sizes[f] for f in code)
        test_lines = sum(sizes[f] for f in tests)
        msg = message.strip()
        if not tests and not judge:
            skipped["no test change"] += 1
        elif not code:
            skipped["tests or docs only"] += 1
        elif len(msg.split()) < MIN_WORDS:
            skipped["message too short to be an instruction"] += 1
        elif lines > max_lines or len(code) > max_files or test_lines > MAX_TEST_LINES:
            skipped["too big for a short task"] += 1
        else:
            out.append({"repo": repo, "commit": sha, "parent": parents.split()[0], "at": when, "message": msg,
                        "files": len(code), "lines": lines, "judged": not tests})
            if len(out) >= limit:
                break
    if prs and len(out) < limit:
        out += _pr_candidates(repo, author=author, since=since, limit=limit - len(out), judge=judge,
                              max_lines=max_lines, max_files=max_files, skip=skip, skipped=skipped)
    return out, skipped


_PR_MERGE = re.compile(r"^Merge pull request #(\d+) from \S+\s*", re.IGNORECASE)


def _pr_candidates(repo: str, *, author: str | None, since: str | None, limit: int, judge: bool,
                   max_lines: int, max_files: int, skip: dict[str, str] | None,
                   skipped: Counter) -> list[dict[str, Any]]:
    """Merged pull requests that fit a short task, newest first: the merge's change against its first
    parent is the whole PR. The instruction is the PR's description (``github.pr_request``), else the
    title GitHub put in the merge message."""
    args = ["log", "--merges", "--first-parent", "--diff-merges=first-parent",
            "--format=%x1e%H%x1f%P%x1f%aI%x1f%B%x1f", "--numstat"]
    if author:
        args.append(f"--author={author}")
    if since:
        args.append(f"--since={since}")
    out: list[dict[str, Any]] = []
    for chunk in _git(repo, *args).split("\x1e"):
        if not chunk.strip():
            continue
        sha, parents, when, message, stat = (chunk.split("\x1f") + [""] * 5)[:5]
        m = _PR_MERGE.match(message.strip())
        if not m:
            skipped["merge of a branch, not a pull request"] += 1
            continue
        if skip and sha[:12] in skip:
            skipped[skip[sha[:12]]] += 1
            continue
        files, sizes = [], {}
        for row in stat.strip().splitlines():
            parts = row.split("\t")
            if len(parts) == 3:
                files.append(parts[2])
                sizes[parts[2]] = sum(int(x) for x in parts[:2] if x.isdigit())
        tests = [f for f in files if TEST_FILE.search(f)]
        code = [f for f in files if f not in tests and not DOCS.search(f)]
        lines = sum(sizes[f] for f in code)
        if not tests and not judge:
            skipped["pull request: no test change"] += 1
        elif not code:
            skipped["pull request: tests or docs only"] += 1
        elif lines > max_lines or len(code) > max_files or sum(sizes[f] for f in tests) > MAX_TEST_LINES:
            skipped["pull request: too big for a short task"] += 1
        else:
            title = message.strip()[m.end():].strip()
            out.append({"repo": repo, "commit": sha, "parent": parents.split()[0], "at": when,
                        "message": title or message.strip(), "files": len(code), "lines": lines,
                        "judged": not tests, "pr": int(m.group(1))})
            if len(out) >= limit:
                break
    return out


REWRITE = """You turn a git commit into the request a developer would have typed to a coding agent \
before the work was done. Write it from the commit message and the diff below.

Rules:
- Describe the behaviour wanted or the problem to fix, the way the person would ask for it.
- Do not reveal the solution: no code from the diff, no description of how it was implemented, no new \
function or variable names the diff introduces. Existing files, functions and commands a person would \
mention are fine.
- Do not mention tests, the commit, or that this was rewritten.
- One short paragraph, at most 120 words. Output only the request."""

_LEAKS = re.compile(r"\b[0-9a-f]{12,40}\b|https?://\S+|\b(fix(es|ed)?|close[sd]?|resolve[sd]?) #\d+\b|"
                    r"^(Signed-off-by|Co-Authored-By|Change-Id):.*$", re.IGNORECASE | re.MULTILINE)


def strip_leaks(text: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]*\(\s*\)", "", _LEAKS.sub("", text))).strip()


def rewrite(c: dict[str, Any], model: str = "claude-code/sonnet") -> str:
    """The commit as a person's request, by ``model`` (free on the person's Claude login by default)."""
    from opentrain.kernel.complete import complete

    diff = _git(c["repo"], "show", "--format=", "--stat", "--patch", "--no-color", c["commit"])
    tests = "\n".join(f for f in _git(c["repo"], "show", "--format=", "--name-only", c["commit"]).splitlines()
                      if TEST_FILE.search(f))
    body = f"Commit message:\n{c['message']}\n\nTest files (hidden from the agent): {tests}\n\nDiff:\n{diff[:20000]}"
    out = complete(model, [{"role": "system", "content": REWRITE}, {"role": "user", "content": body}],
                   max_tokens=400, timeout=240).text
    return strip_leaks(out)


def commit_text(message: str) -> str:
    """A commit message as the start of an instruction: no leaks, no lines narrating the testing."""
    from opentrain.data.instruction_check import strip_narration

    return strip_narration(strip_leaks(message))


def instruction_for(c: dict[str, Any], state: Path | None = None) -> tuple[str, dict[str, Any]]:
    """The instruction for a candidate before its tests are known (they are appended later by the miner),
    and where its parts came from. See the module docstring for the order."""
    from opentrain.data import github

    files = _git(c["repo"], "diff", "--name-only", "--no-renames", c["parent"], c["commit"]).split()
    if c.get("pr"):
        text, meta = github.pr_request(c["repo"], c["pr"], state)
        if text:
            return commit_text(text), {"instruction_source": f"pull request #{c['pr']}", **meta}
        return commit_text(c["message"]), {"instruction_source": f"pull request #{c['pr']} title"}
    head = commit_text(c["message"])
    extra, meta = github.context(c["repo"], c["commit"], c["message"], files, state)
    if extra:
        return f"{head}\n\n{commit_text(extra)}", {"instruction_source": "commit message + GitHub", **meta}
    return head, {"instruction_source": "commit message", **meta}


def verdict_for(c: dict[str, Any]) -> Verdict:
    """The commit dressed as a judged session, so the session miner builds and certifies it."""
    when = datetime.fromisoformat(c["at"])
    when = when if when.tzinfo else when.replace(tzinfo=UTC)
    instruction = c.get("instruction") or commit_text(c["message"])
    s = Session(session_id=f"commit-{c['commit'][:12]}", agent="git", path=f"{c['repo']}@{c['commit']}",
                cwd=c["repo"], git_branch=None, started_at=when, ended_at=when, instruction=instruction,
                human_turns=1, prompts=[instruction])
    rs = RepoState(root=c["repo"], base_commit=c["parent"], tests_in_repo=True, reference_commit=c["commit"])
    return Verdict(session=s, repo=rs, passed=["instruction", "edits", "repo state", "tests in repo"], skip=None)


def main_repos(paths: list[str], others: list[str] | None = None) -> list[str]:
    """Each repo once: worktrees resolve to their main clone, and clones of the same project (same first
    commit) collapse to the one with the most history. Folders that are gone or not repos are dropped.

    ``others``: more clones on the machine (``traces.sft.known_repos``). A session often worked in a
    scratch clone; when the person's main clone of the same project has more history, it is used instead.
    Projects only in ``others`` are not added."""
    best: dict[str, tuple[int, str]] = {}
    wanted: set[str] = set()
    for i, p in enumerate([*paths, *(others or [])]):
        extra = i >= len(paths)
        if not p or not Path(p).is_dir():
            continue
        common = _git(p, "rev-parse", "--path-format=absolute", "--git-common-dir").strip()
        if not common:
            continue
        root = str(Path(common).parent) if Path(common).name == ".git" else p
        first = _git(root, "rev-list", "--max-parents=0", "HEAD").split()
        count = _git(root, "rev-list", "--count", "HEAD").strip()
        if not first or not count.isdigit():
            continue
        key = min(first)
        if extra and key not in wanted:
            continue
        wanted.add(key)
        if key not in best or int(count) > best[key][0]:
            best[key] = (int(count), root)
    return [root for _, root in sorted(best.values(), reverse=True)]


def _mined_commits(state: Path) -> set[str]:
    """Every commit (first 12 characters) that is already a task, read once per mining run."""
    from opentrain.data.tasks import HeldoutStore, Store

    return {t.source_session[len("commit-"):] for store in (Store(state), HeldoutStore(state)) for t in store
            if (t.source_session or "").startswith("commit-")}


def _interfaces(task, text: str = "") -> str:
    """What the task's tests need that no description says (new names, exact text): a rewritten request
    keeps it, or nothing tells the solver what to call its new function or what to print."""
    from opentrain.recipes.data.interfaces import test_contract

    return test_contract(task.repo, task.base_commit, task.reference_commit, task.test_files, text)


def _set_instruction(state: Path, task_id: str, text: str) -> None:
    from opentrain.data.tasks import HeldoutStore, Store

    for store in (Store(state), HeldoutStore(state)):
        if task_id in store:
            (store.folder(task_id) / "instruction.md").write_text(text + _interfaces(store.get(task_id), text))


def rewrite_tasks(state: Path, task_ids: list[str] | None = None, model: str = "claude-code/sonnet",
                  say=None) -> dict[str, Any]:
    """Rewrite tasks made from commits into the request a person would have typed (the commit message
    alone is often too vague: even a strong model then guesses at the change). Training and sealed tasks
    alike, so the model is tested on the same kind of request it trains on; a sealed task's text goes only
    to the rewriting call, never to the agent. Each task keeps its tests; only instruction.md changes, and
    the old text is kept beside it."""
    import json as _json

    from opentrain.data.tasks import HeldoutStore, Store

    done, failed = [], []
    for store in (Store(state), HeldoutStore(state)):
        for t in store:
            if task_ids is not None and t.task_id not in task_ids:
                continue
            if not (t.source_session or "").startswith("commit-"):
                continue
            folder = store.folder(t.task_id)
            msg = _git(t.repo, "log", "-1", "--format=%B", t.reference_commit).strip()
            c = {"repo": t.repo, "commit": t.reference_commit, "message": msg}
            try:
                text = rewrite(c, model)
            except Exception as exc:  # noqa: BLE001 - keep the old instruction, and say so
                failed.append({"task_id": t.task_id, "error": f"{type(exc).__name__}: {str(exc)[:160]}"})
                continue
            if not text.strip():
                continue
            old = folder / "instruction.md"
            (folder / "instruction.original.md").write_text(old.read_text())
            old.write_text(text + _interfaces(t, text))
            meta_p = folder / "meta.json"
            meta = _json.loads(meta_p.read_text()) if meta_p.exists() else {}
            meta["instruction_source"] = f"rewritten by {model}"
            meta_p.write_text(_json.dumps(meta, indent=2))
            done.append(t.task_id)
            if say:
                say(f"rewrote {t.task_id}")
    return {"rewritten": len(done), "failed": failed, "ids": done}



MAX_SESSION_WORDS = 400
"""The person's session requests kept in an instruction, at most (a pasted log is not the request)."""


def session_requests(state: Path, repo: str, lines: set[str], when: str = "") -> list[tuple[str, str, str, str, bool]]:
    """The person's imported requests whose edits made these added lines: (at, trace, request key, prompt
    cleaned and scrubbed, whether it opened its session).

    Conservative: at least three of the lines, at least half of the request's additions, in the same
    repository and (``when``: the commit's time) before the commit."""
    from opentrain.data.tasks import repo_identity
    from opentrain.data.traces.quality import added_lines
    from opentrain.data.traces.scrub import scrub
    from opentrain.kernel.tools.coding import _read_jsonl
    from opentrain.recipes.data.traces_sft import clean_prompt

    cutoff = datetime.fromisoformat(when) if when else None
    matched = []
    for row in _read_jsonl(state / "traces" / "sessions.jsonl"):
        meta = row.get("meta") or {}
        if not meta.get("repo") or repo_identity(meta["repo"]) != repo_identity(repo):
            continue
        for req in meta.get("requests", []):
            if req.get("at") and cutoff:
                at = datetime.fromisoformat(req["at"])
                if not at.tzinfo:
                    at = at.replace(tzinfo=UTC)
                if at > cutoff:
                    continue
            chunk = row["messages"][req["start"]:req["end"]]
            additions = {ln.strip() for values in added_lines({"messages": chunk}).values() for ln in values}
            overlap = additions & lines
            if len(overlap) < 3 or len(overlap) / max(1, len(additions)) < .5:
                continue
            prompt = chunk[0].get("content", "")
            if isinstance(prompt, list):
                prompt = "".join(p.get("text", "") for p in prompt)
            prompt = scrub(clean_prompt(prompt))
            if prompt.strip():
                matched.append((req.get("at", ""), meta["trace"], req["key"], prompt.strip(), req.get("request") == 0))
    return matched


def link_session_instruction(state: Path, task_id: str) -> dict[str, Any]:
    """Make the person's own request, from the coding session that made the commit, the task's instruction.

    Match committed added lines to imported request edits, conservatively: at least three meaningful lines,
    at least half of the request's additions present in the commit, in the same repository and before the
    commit. The requests that read on their own (:func:`opentrain.data.mine.leans_on_chat`) become the
    instruction, verbatim and scrubbed like every imported prompt, in place of the commit message: the commit
    was written for reviewers, the request is what the person asked an agent to do. The commit message stays
    when nothing links, when every linked request leans on the chat before it ("no so why was it slow?"), or
    when the request fails the instruction check; the reason is kept in meta.json. No model rewrites anything.
    ``instruction_source`` in task.toml says which it is (``session`` or ``commit``).
    """
    import dataclasses
    import json

    from opentrain.data.instruction_check import check, strip_answer
    from opentrain.data.mine import leans_on_chat
    from opentrain.data.tasks import HeldoutStore, Store, read_task, repo_identity, task_toml
    from opentrain.data.traces.quality import added_lines
    from opentrain.data.traces.scrub import scrub
    from opentrain.kernel.tools.coding import _read_jsonl
    from opentrain.recipes.data.traces_sft import clean_prompt

    store = next((s for s in (Store(state), HeldoutStore(state)) if task_id in s), None)
    if store is None:
        return {}
    task = store.get(task_id)
    patch = _git(task.repo, "diff", "--unified=0", task.base_commit, task.reference_commit)
    lines = {ln[1:].strip() for ln in patch.splitlines() if ln.startswith("+") and not ln.startswith("+++")
             and len(ln[1:].strip()) >= 8}
    when = _git(task.repo, "show", "-s", "--format=%aI", task.reference_commit).strip()
    matched = session_requests(state, task.repo, lines, when)
    if not matched:
        return {}
    matched = sorted(set(matched))
    result: dict[str, Any] = {"linked_sessions": sorted({m[1] for m in matched}),
                              "linked_requests": [m[2] for m in matched]}
    asks, leaning = [], []
    for m in matched:
        why = leans_on_chat(m[3], m[4])
        if why:
            leaning.append(f"{m[2]}: {why}")
        elif m[3] not in asks:
            asks.append(m[3])
    folder = store.folder(task_id)
    current = (folder / "instruction.md").read_text()
    words = ""
    if asks:
        words = "\n\n".join(asks)
        if len(words.split()) > MAX_SESSION_WORDS:
            words = " ".join(words.split()[:MAX_SESSION_WORDS]) + " ..."
        words = strip_answer(words, task.repo, task.base_commit, task.reference_commit, task.test_files)
    if not asks:
        result["session_words"] = "not used, kept the commit message: every linked request leans on the chat " \
                                  "before it (" + "; ".join(leaning)[:300] + ")"
    else:
        text = words + _interfaces(task, words)
        text, problems = check(text, task.repo, task.base_commit, task.reference_commit, task.test_files)
        if problems or not words.strip():
            result["session_words"] = "not used, kept the commit message: " + (
                "; ".join(problems) or "nothing left after the leak check")
        else:
            original = folder / "instruction.original.md"
            if not original.exists():
                original.write_text(current)
            (folder / "instruction.md").write_text(text)
            (folder / "task.toml").write_text(task_toml(dataclasses.replace(read_task(folder),
                                                                            instruction_source="session")))
            result["session_words"] = "used as the instruction"
            if leaning:
                result["session_requests_left_out"] = leaning
    meta_path = folder / "meta.json"
    metadata = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if result["session_words"] == "used as the instruction":
        metadata["instruction_source"] = "session request"
    metadata.update(result)
    meta_path.write_text(json.dumps(metadata, indent=2))
    return result


def _note(state: Path, task_id: str, info: dict[str, Any]) -> None:
    """Record where a task's instruction came from in its meta.json."""
    import json

    from opentrain.data.tasks import HeldoutStore, Store

    if not info:
        return
    for store in (Store(state), HeldoutStore(state)):
        if task_id in store:
            path = store.folder(task_id) / "meta.json"
            meta = json.loads(path.read_text()) if path.exists() else {}
            meta.update(info)
            path.write_text(json.dumps(meta, indent=2))


def recheck_instruction(state: Path, task_id: str) -> list[str]:
    """Run the instruction check on a stored task's current instruction (after the session messages were
    linked in). A path it can fix is fixed in place; a task with problems left is removed from the store,
    and the problems are returned."""
    import shutil

    from opentrain.data.instruction_check import check
    from opentrain.data.tasks import HeldoutStore, Store

    for store in (Store(state), HeldoutStore(state)):
        if task_id not in store:
            continue
        t = store.get(task_id)
        text, problems = check(t.instruction, t.repo, t.base_commit, t.reference_commit, t.test_files)
        if problems:
            if isinstance(store, HeldoutStore):
                return problems  # a sealed task is never removed here; the caller only reports it
            shutil.rmtree(store.folder(task_id))
            return problems
        if text != t.instruction:
            (store.folder(task_id) / "instruction.md").write_text(text)
        return []
    return []


def mine_history(state: Path, repos: list[str], *, author: str | None = None, since: str | None = None,
                 limit: int = 200, timeout: float = 180, rewrite_with: str | None = None,
                 verifier: str = "tests", checks: list[str] | None = None, max_lines: int = MAX_LINES,
                 workers: int = 4, retry: bool = False, say=None) -> dict[str, Any]:
    """Build and certify short tasks from each repo's commits; one row per commit tried.

    ``limit`` is per repo. ``author`` None takes every author's commits (the repo's work is the person's
    codebase); pass an email to keep one person's. ``verifier``: "tests" (default: only commits that
    changed tests, checked by those tests), "auto" (also code-only commits, checked by a judge; these are
    training tasks only, never sealed) or "judge". Each commit is certified first (the reference passes,
    doing nothing fails) and only an accepted one is rewritten by ``rewrite_with`` into the request a
    person would have typed, so no model call is spent on a commit that cannot be a task.

    Commits already made into tasks, and (unless ``retry``) commits whose rejection no environment fix can
    change, are passed over without using up ``limit``. Every rejection is logged with its command and the
    end of its output (``mine.record_rejections``)."""
    from concurrent.futures import ThreadPoolExecutor

    from opentrain.data.mine import record_rejections, settled_commits

    rows: list[dict[str, Any]] = []
    skipped: Counter = Counter()
    todo: list[dict[str, Any]] = []
    mined = _mined_commits(state)
    decided = {c: "already a task" for c in mined}
    if not retry:
        decided.update({c: "rejected before (cannot change)" for c in settled_commits(state) if c not in mined})
    for repo in repos:
        if not Path(repo, ".git").exists():
            rows.append({"repo": repo, "outcome": "rejected", "reason": "not a git repo"})
            continue
        try:
            found, why = candidates(repo, author=author or None, since=since, limit=max(1, int(limit)),
                                    judge=verifier != "tests", max_lines=max_lines, skip=decided)
        except Exception as exc:  # noqa: BLE001 - one odd repo must not cost the others
            rows.append({"repo": repo, "outcome": "rejected", "reason": "error",
                         "detail": f"reading its history: {type(exc).__name__}: {exc}"[:400]})
            continue
        if verifier == "judge":
            for c in found:
                c["judged"] = True
        skipped.update(why)
        fresh = found
        todo += fresh
        if say:
            say(f"{Path(repo).name}: {len(fresh)} short commits to certify"
                f" ({sum(why.values())} others skipped: {', '.join(f'{v} {k}' for k, v in why.most_common(3))})")

    def one(c: dict[str, Any]) -> dict[str, Any]:
        base = {"repo": c["repo"], "commit": c["commit"][:12], "message": c["message"].splitlines()[0][:100],
                "lines": c["lines"], "verifier": "judge" if c.get("judged") else "tests",
                **({"pr": c["pr"]} if c.get("pr") else {})}
        try:
            c["instruction"], c["instruction_meta"] = instruction_for(c, state)
        except Exception as exc:  # noqa: BLE001 - GitHub or git trouble: fall back to the commit's own words
            c["instruction"], c["instruction_meta"] = commit_text(c["message"]), {
                "instruction_source": "commit message", "github_error": f"{type(exc).__name__}: {exc}"[:200]}
        try:
            r = {**base, **mine_one(verdict_for(c), state, timeout, judged=bool(c.get("judged")),
                                    checks=checks if c.get("judged") else None)}
        except MineError as exc:
            return {**base, "outcome": "rejected", "reason": exc.reason, "detail": exc.detail}
        except Exception as exc:  # noqa: BLE001 - one odd commit must not cost the batch
            return {**base, "outcome": "rejected", "reason": "error", "detail": f"{type(exc).__name__}: {exc}"[:400]}
        if r["outcome"] == "accepted":
            _note(state, r["task_id"], c.get("instruction_meta") or {})
            r.update(link_session_instruction(state, r["task_id"]))
        if r["outcome"] == "accepted" and rewrite_with and not r.get("linked_sessions"):
            try:
                _set_instruction(state, r["task_id"], rewrite(c, rewrite_with))
            except Exception as exc:  # noqa: BLE001 - keep the stripped message, and say so
                r["rewrite"] = f"kept the commit message ({type(exc).__name__}: {str(exc)[:120]})"
        if say:
            say(f"  {base['commit']} {r['outcome']}: {r.get('reason', '')}")
        return r

    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        rows += list(pool.map(one, todo))
    record_rejections(state, rows, "history")
    outcomes = Counter(r["outcome"] for r in rows)
    return {"tried": len(rows), "accepted": outcomes["accepted"], "kept": outcomes["kept"],
            "rejected": outcomes["rejected"],
            "reasons": dict(Counter(r["reason"] for r in rows if r["outcome"] == "rejected").most_common()),
            "not_tried": dict(skipped.most_common()), "rows": rows}
