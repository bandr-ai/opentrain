"""Is a task's instruction something the agent in the box can act on?

Two ways an instruction leaves the agent unable to act, both seen in real runs:

- a path from the wrong folder (``tests/test_x.py`` where the file is ``api/tests/test_x.py``);
- it leans on something outside the box ("Harden PR 41 review edge cases", "like u said", "as discussed")
  and says nothing more, or stops mid-sentence ("...then make the").

Naming a test that only the grader brings is not a problem: grading tests are hidden by design.

``check`` fixes what it can without a model (a path with exactly one match in the repo is rewritten to
the full path) and returns the rest as problems; a task with a problem is not kept, with the reason. A detailed
instruction (``SELF_CONTAINED`` words or more besides the problem) is kept: "per review on #47: ..." followed by
the whole request, or "same rule as faa_grpo/muse/build.py" inside a long description, are context, not the ask.

Two more deterministic clean-ups the miner applies before the check:

- :func:`strip_narration` drops lines that narrate how the work was checked ("Adds a regression test...",
  "Verified on ...", "Tests: ..."): they describe the hidden tests or the author's checking, not the request.
- :func:`strip_answer` drops any instruction line that reproduces a line of the answer's code (a commit
  message or PR description that quotes the fix).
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
_CONTRACT = re.compile(r"\n\nThe tests (?:will call|check for)")
_NARRATION = re.compile(
    r"^\s*(?:[-*]\s*)?(?:"
    r"(?:adds?|added|adding|new|includes?|with|plus)\s+(?:an?\s+)?(?:\w+\s+){0,2}(?:regression\s+)?tests?\b"
    r"|(?:tests?|testing|test plan|validation|verification|verified|checked)\b\s*[:(-]"
    r"|verified (?:on|with|by|against|that)\b|tested (?:on|with|by|against|locally)\b"
    r"|\d+ (?:tests? )?passed\b|all tests pass)", re.IGNORECASE)
MIN_ANSWER_LINE = 24
"""A shorter line of code (``return x``, ``}``) is too common to count as quoting the answer."""


def _git(repo: str, *args: str) -> str:
    return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True).stdout


def check(instruction: str, repo: str, base: str, ref: str, test_files: tuple[str, ...] | list[str] = ()
          ) -> tuple[str, list[str]]:
    """The instruction with fixable paths made full, and the problems left (empty: it can be used).

    Only the part a person wrote is checked: the "names your code must provide" block the miner appends
    lists interfaces on purpose."""
    m = _CONTRACT.search(instruction)
    head, tail = (instruction[:m.start()], instruction[m.start():]) if m else (instruction, "")
    text = _SQUASH.sub("", head)  # "Fix the parser (#47)": GitHub's squash-merge suffix, not a reference to read
    long_enough = len(_OUTSIDE.sub(" ", text).split()) >= SELF_CONTAINED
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
        elif long_enough:
            continue  # a side reference inside a full description ("same rule as other_repo/x.py")
        elif not matches and "/" in path:
            problems.append(f"names {path}, which is not in the repo")
        elif len(matches) > 1:
            problems.append(f"names {path}, which matches {len(matches)} files")

    # Naming a test the grader adds is fine: the grader's tests are hidden by design (as in SWE-bench), and
    # not running them is the model's miss, not the task's.

    m = _OUTSIDE.search(text)
    if m and not long_enough:
        problems.append(f"points outside the box: {m.group(0)!r}")
    stripped = text.strip()
    if len(stripped.split()) < MIN_WORDS:
        problems.append(f"too short to act on ({len(stripped.split())} words)")
    elif _DANGLING.search(stripped):
        problems.append("cut off mid-sentence")
    return text + tail, problems


def strip_narration(text: str) -> str:
    """The text without lines (and bullet items) that narrate testing or verification."""
    out: list[str] = []
    skipping = False
    for line in text.splitlines():
        if _NARRATION.match(line):
            skipping = True  # the bullet's continuation lines go with it
            continue
        if skipping and line.startswith((" ", "\t")) and line.strip():
            continue
        skipping = False
        out.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def strip_answer(text: str, repo: str, base: str, ref: str, test_files: tuple[str, ...] | list[str] = ()) -> str:
    """The text without lines that reproduce a line the answer adds (its code, not its tests)."""
    from opentrain.data.bench.gitstate import TEST_FILE

    diff = _git(repo, "diff", "--no-color", "-U0", "--no-renames", base, ref)
    added: set[str] = set()
    path = ""
    for line in diff.splitlines():
        if line.startswith("+++ "):
            path = line[6:] if line.startswith("+++ b/") else ""
        elif line.startswith("+") and path and path not in test_files and not TEST_FILE.search(path):
            body = line[1:].strip()
            if len(body) >= MIN_ANSWER_LINE:
                added.add(body)
    if not added:
        return text
    keep = [ln for ln in text.splitlines() if ln.strip().strip("`").strip() not in added]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(keep)).strip()


def problems_of(task: Any) -> list[str]:
    """The problems of a stored task's current instruction."""
    return check(task.instruction, task.repo, task.base_commit, task.reference_commit, task.test_files)[1]
