"""Is a task's instruction something the agent in the box can act on?

Two ways an instruction leaves the agent unable to act, both seen in real runs:

- a path from the wrong folder (``tests/test_x.py`` where the file is ``api/tests/test_x.py``);
- it leans on something outside the box ("Harden PR 41 review edge cases", "like u said", "as discussed")
  and says nothing more, or stops mid-sentence ("...then make the").

Naming a test that only the grader brings is not a problem: grading tests are hidden by design.

``check`` fixes what it can without a model (a path with exactly one match in the repo is rewritten to
the full path) and returns the rest as problems; a task with a problem is not kept, with the reason.
"""

from __future__ import annotations

import re
import subprocess
from typing import Any

_PATH = re.compile(r"(?<![\w/.-])((?:[\w.-]+/)*[\w.-]+\.(?:py|pyi|ts|tsx|js|jsx|mjs|cjs|go|rs|rb|java|kt|swift|"
                   r"c|cc|cpp|h|hpp|cs|php|scala|sh|sql|toml|yaml|yml|json|vue|svelte))(?![\w/])")
_TEST_NAME = re.compile(r"(?<![\w/.-])(test_[A-Za-z0-9_]+|Test[A-Z][A-Za-z0-9_]+)(?![\w.])")  # not part of a path
_OUTSIDE = re.compile(
    r"\b(?:PR|pull request|issue)\s*#?\s*\d+|(?<![\w&])#\d{2,}\b|github\.com/[^\s]+/(?:pull|issues)/\d+"
    r"|\bas (?:we )?discussed\b|\blike (?:u|you) said\b|\b(?:see|from|in) (?:the )?(?:chat|thread|slack)\b"
    r"|\b(?:same|as) (?:as )?before\b|\bthe (?:above|previous) (?:message|comment|review)\b",
    re.IGNORECASE)
_DANGLING = re.compile(r"\b(?:the|a|an|to|and|or|of|with|for|make|then|but)\s*$", re.IGNORECASE)
MIN_WORDS = 3
SELF_CONTAINED = 25
"""Words after which a mention of a PR, an issue or a review is provenance ("per review on #47: ..."), not the
instruction itself: the message goes on to say what to do."""
_SQUASH = re.compile(r"[ \t]*\(#\d+\)")


def _git(repo: str, *args: str) -> str:
    return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True).stdout


def check(instruction: str, repo: str, base: str, ref: str, test_files: tuple[str, ...] | list[str] = ()
          ) -> tuple[str, list[str]]:
    """The instruction with fixable paths made full, and the problems left (empty: it can be used).

    Only the part a person wrote is checked: the "names your code must provide" block the miner appends
    lists interfaces on purpose."""
    head, sep, tail = instruction.partition("\n\nThe tests will call")
    text = _SQUASH.sub("", head)  # "Fix the parser (#47)": GitHub's squash-merge suffix, not a reference to read
    problems: list[str] = []

    at_base = set(_git(repo, "ls-tree", "-r", "--name-only", base).splitlines())
    added = set(_git(repo, "diff", "--name-only", "--diff-filter=A", "--no-renames", base, ref).splitlines())
    known = at_base | added
    for path in sorted(set(_PATH.findall(text)), key=len, reverse=True):
        if path in known:
            continue
        matches = [k for k in known if k.endswith("/" + path)]
        if len(matches) == 1:
            text = re.sub(rf"(?<![\w/.-]){re.escape(path)}(?![\w/])", matches[0], text)
        elif not matches and "/" in path:
            problems.append(f"names {path}, which is not in the repo")
        elif len(matches) > 1:
            problems.append(f"names {path}, which matches {len(matches)} files")

    # Naming a test the grader adds is fine: the grader's tests are hidden by design (as in SWE-bench), and
    # not running them is the model's miss, not the task's.

    m = _OUTSIDE.search(text)
    if m and len(_OUTSIDE.sub(" ", text).split()) < SELF_CONTAINED:
        problems.append(f"points outside the box: {m.group(0)!r}")
    stripped = text.strip()
    if len(stripped.split()) < MIN_WORDS:
        problems.append(f"too short to act on ({len(stripped.split())} words)")
    elif _DANGLING.search(stripped):
        problems.append("cut off mid-sentence")
    return text + sep + tail, problems


def problems_of(task: Any) -> list[str]:
    """The problems of a stored task's current instruction."""
    return check(task.instruction, task.repo, task.base_commit, task.reference_commit, task.test_files)[1]
