"""What GitHub knows about a commit, for its task's instruction: the PR or issue its message names, the
review comments it answers, and the PR it shipped in.

A commit message is often a pointer, not a request: "Address PR 127 review findings" says nothing the agent
can act on, but PR 127's review comments (made before the commit, on the files it changes) are exactly what
was asked. A squash-merged commit, or a commit that is most of a small PR, is better described by the PR's
own description than by its one-line title. Both are a person's words, so no model writes any of it.

Everything is read with the person's own ``gh`` login and nothing is written. Every answer is cached in the
project state, so a PR is fetched once per project. Without ``gh``, without a login or without a GitHub
remote, every function returns nothing and mining goes on with the commit message alone.
"""

from __future__ import annotations

import json
import re
import subprocess
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

SMALL_PR_LINES = 400
"""A PR changing at most this many lines (tests included) is small enough that its description says what a
single commit in it did. A larger PR's description is about other work too (it would mislead)."""
SMALL_PR_COMMITS = 5
MAX_CONTEXT_WORDS = 350
"""PR text kept in an instruction, at most: the request, not the whole review thread."""

_REF = re.compile(r"\b(?:PR|pull request|issue)\s*#?\s*(\d+)\b|(?<![\w&/])#(\d+)\b", re.IGNORECASE)
_REMOTE = re.compile(r"github\.com[:/]+([\w.-]+)/([\w.-]+?)(?:\.git)?/?$")
_lock = threading.Lock()


def references(message: str) -> list[int]:
    """The PR and issue numbers a commit message names, in order ("PR 127", "#47", "re-fix of #149")."""
    out: list[int] = []
    for m in _REF.finditer(message):
        n = int(m.group(1) or m.group(2))
        if n not in out:
            out.append(n)
    return out


def slug(repo: str) -> str | None:
    """``owner/name`` of the repo's GitHub remote (origin first), or None."""
    r = subprocess.run(["git", "-C", repo, "remote", "-v"], capture_output=True, text=True)
    rows = sorted(r.stdout.splitlines(), key=lambda ln: not ln.startswith("origin"))
    for line in rows:
        parts = line.split()
        if len(parts) >= 2 and (m := _REMOTE.search(parts[1])):
            return f"{m.group(1)}/{m.group(2)}"
    return None


def _cache_path(state: Path | None) -> Path | None:
    return Path(state) / "github.json" if state else None


def _read_cache(state: Path | None) -> dict[str, Any]:
    p = _cache_path(state)
    if p and p.is_file():
        try:
            return json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            return {}
    return {}


def api(path: str, state: Path | None = None) -> Any:
    """``gh api path``, cached in the project state; None when gh cannot answer. A missing PR (404) is
    cached as None too; any other failure (offline, no login) is not, so a later run can try again."""
    with _lock:
        cache = _read_cache(state)
        if path in cache:
            return cache[path]
    try:
        r = subprocess.run(["gh", "api", path], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode == 0:
        try:
            value = json.loads(r.stdout)
        except json.JSONDecodeError:
            return None
    elif "Not Found" in r.stderr or "HTTP 404" in r.stderr:
        value = None
    else:
        return None
    p = _cache_path(state)
    if p:
        with _lock:
            cache = _read_cache(state)
            cache[path] = value
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(cache))
            tmp.replace(p)
    return value


def clean(text: str | None) -> str:
    """A PR description or review comment as a request: no code blocks (they are usually the proposed fix),
    no folded sections, HTML comments, images, checkboxes or bot rating lines, and no sections that narrate
    how the work was checked (Validation, Testing, Test plan)."""
    t = text or ""
    t = re.sub(r"<!--.*?-->", "", t, flags=re.S)
    t = re.sub(r"<details>.*?</details>", "", t, flags=re.S | re.I)
    t = re.sub(r"```.*?(```|$)", "", t, flags=re.S)
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", t)
    # a bot's later edit ("✅ Addressed in commit 96c9104"): the future, and a commit id
    t = re.sub(r"[✅✔☑️]*\s*Addressed in commits?\s+[0-9a-f]{7,40}(?:\s*(?:,|and|to)\s*[0-9a-f]{7,40})*\.?", "",
               t, flags=re.I)
    t = re.sub(r"<[^>\n]+>", "", t)
    keep: list[str] = []
    skipping = False
    for line in t.splitlines():
        head = re.match(r"^\s*#{1,6}\s*(.+?)\s*$", line)
        if head:
            skipping = bool(re.match(r"(validation|testing|tests?|test plan|verification|how (was this|i) tested|"
                                     r"screenshots?|checklist|reviewer notes?)\b", head.group(1), re.I))
            if skipping:
                continue
        if skipping:
            continue
        if re.match(r"^\s*[-*]\s*\[[ xX]\]", line):  # checkbox lists
            continue
        if re.match(r"^\s*(_[^_]+_\s*\|\s*)+_[^_]+_\s*$", line):  # "_Data Integrity_ | _Major_ | _Quick win_"
            continue
        keep.append(line.rstrip())
    out = re.sub(r"\n{3,}", "\n\n", "\n".join(keep)).strip()
    words = out.split()
    if len(words) > MAX_CONTEXT_WORDS:
        # cut at a line boundary under the limit
        cut, count = [], 0
        for line in out.splitlines():
            count += len(line.split())
            if count > MAX_CONTEXT_WORDS:
                break
            cut.append(line)
        out = "\n".join(cut).rstrip()
    return out


def _when(s: str) -> datetime | None:
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except (AttributeError, ValueError):
        return None


def review_requests(repo_slug: str, number: int, before: datetime, files: set[str],
                    state: Path | None = None) -> list[tuple[str, str]]:
    """(path, comment) for the PR's inline review comments made before ``before`` on ``files``: what a
    commit that "addresses the review" was asked to do. Replies in a thread are left out."""
    rows = api(f"repos/{repo_slug}/pulls/{number}/comments?per_page=100", state) or []
    out: list[tuple[str, str]] = []
    for c in rows if isinstance(rows, list) else []:
        at = _when(c.get("created_at", ""))
        if c.get("in_reply_to_id") or not at or at > before or c.get("path") not in files:
            continue
        body = clean(c.get("body"))
        if body:
            out.append((c["path"], body))
    return out


def _large(pull: Any) -> str:
    """Why a PR is too large for its description to stand for one commit ("4500 lines, 40 commits"), or ""."""
    if not isinstance(pull, dict):
        return ""
    lines, commits = (pull.get("additions") or 0) + (pull.get("deletions") or 0), pull.get("commits") or 0
    return f"{lines} lines, {commits} commits" if lines > SMALL_PR_LINES or commits > SMALL_PR_COMMITS else ""


def context(repo: str, commit: str, message: str, files: list[str], state: Path | None = None,
            ) -> tuple[str, dict[str, Any]]:
    """Text to add under a commit message, and what it came from (for the task's meta.json).

    - For each PR or issue the message names (at most two): the review comments the commit answers when it
      is a PR with comments on the commit's files before the commit; else its title and description.
    - Else, the PR the commit shipped in, when that PR is small (its description is about this change).
    Empty when GitHub has nothing usable."""
    repo_slug = slug(repo)
    if not repo_slug:
        return "", {}
    r = subprocess.run(["git", "-C", repo, "show", "-s", "--format=%cI", commit], capture_output=True, text=True)
    before = _when(r.stdout.strip())
    if before is None:
        return "", {}
    changed = set(files)
    parts: list[str] = []
    meta: dict[str, Any] = {}
    for n in references(message)[:2]:
        issue = api(f"repos/{repo_slug}/issues/{n}", state)
        if not isinstance(issue, dict) or not issue.get("title"):
            continue
        is_pr = "pull_request" in issue
        asks = review_requests(repo_slug, n, before, changed, state) if is_pr else []
        kind = "PR" if is_pr else "issue"
        if asks:
            lines = [f"The review comments on {kind} #{n} (\"{issue['title']}\") that this change answers:"]
            lines += [f"- {path}: {' '.join(body.split())}" for path, body in asks]
            parts.append("\n".join(lines))
            meta.setdefault("github", []).append({"number": n, "kind": kind, "used": "review comments",
                                                  "comments": len(asks)})
        else:
            if is_pr and (size := _large(api(f"repos/{repo_slug}/pulls/{n}", state))):
                # a large PR's description is about the whole PR, and can name this commit's fix
                meta.setdefault("github", []).append({"number": n, "kind": kind, "used": f"no (large PR: {size})"})
                continue
            body = clean(issue.get("body"))
            parts.append(f"{kind} #{n}: {issue['title']}" + (f"\n\n{body}" if body else ""))
            meta.setdefault("github", []).append({"number": n, "kind": kind, "used": "description"})
    if not parts:
        pulls = api(f"repos/{repo_slug}/commits/{commit}/pulls", state)
        for p in pulls if isinstance(pulls, list) else []:
            full = api(f"repos/{repo_slug}/pulls/{p['number']}", state)
            if not isinstance(full, dict):
                continue
            if size := _large(full):
                meta.setdefault("github", []).append({"number": p["number"], "kind": "PR",
                                                      "used": f"no (large PR: {size})"})
                continue
            body = clean(full.get("body"))
            if body or full.get("title"):
                parts.append(f"From the pull request it shipped in (#{p['number']}): {full.get('title', '')}"
                             + (f"\n\n{body}" if body else ""))
                meta.setdefault("github", []).append({"number": p["number"], "kind": "PR", "used": "description"})
            break
    return "\n\n".join(parts), meta


def pr_request(repo: str, number: int, state: Path | None = None) -> tuple[str, dict[str, Any]]:
    """A merged PR as a request: its title and description. Empty when GitHub cannot say."""
    repo_slug = slug(repo)
    pull = api(f"repos/{repo_slug}/pulls/{number}", state) if repo_slug else None
    if not isinstance(pull, dict) or not pull.get("title"):
        return "", {}
    body = clean(pull.get("body"))
    return (pull["title"] + (f"\n\n{body}" if body else ""),
            {"github": [{"number": number, "kind": "PR", "used": "description"}]})
