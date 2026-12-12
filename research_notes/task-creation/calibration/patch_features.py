"""Static patch features from unified-diff TEXT, matching opentrain/data/tier.py::features as closely as
possible without a checkout.

tier.py runs `git diff -U0` and reads git's hunk headers. Dataset patches are -U3 (3 lines of context), so:

- hunks / spread: exact. A -U3 hunk is re-split into the -U0 hunks git would emit (maximal runs of
  '+'/'-' lines; the edit script is the same at any -U, only context differs). Old-file start/count per
  sub-hunk is tracked from the -U3 header the same way git writes a -U0 header (pure insertion:
  start = old line before the insertion, count = 0).
- functions: approximated. git's default funcname (no .gitattributes driver) is the nearest line ABOVE
  the hunk in the old file that starts with [A-Za-z_$]. For each -U0 sub-hunk we scan the old-side lines
  (context and '-') inside the -U3 hunk that precede it, nearest first; if one qualifies it is the header,
  otherwise the -U3 hunk's own header text (git computed it from the line above the context, which is
  also above the sub-hunk) is used. The only miss: a qualifying line that sits in the -U3 context but
  the true -U0 header would have found it too, so this is exact up to git's 80-char header truncation
  and custom diff drivers. Names are extracted with tier.py's _NAME regex.
- named: tier.py greps the full test files at the reference commit. We only have `test_patch`, so we
  grep the test diff text (added + context + removed lines). This under-counts mentions that live
  elsewhere in an unchanged part of the test file.
- files: code files (docs filtered with tier.py's DOCS regex; SWE-bench gold patches already exclude tests).
- added / deleted: '+'/'-' lines in those files.
"""

from __future__ import annotations

import re

DOCS = re.compile(r"(\.(md|mdx|rst|txt|png|jpe?g|gif|svg|lock)$|(^|/)(docs?|LICENSE|CHANGELOG)\b)", re.IGNORECASE)
_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@ ?(.*)$")
_NAME = re.compile(r"(?:def|class|function|func|fn|async def|interface|struct|impl)\s+([A-Za-z_][\w]*)"
                   r"|([A-Za-z_][\w]*)\s*(?:=\s*(?:async\s*)?\(|\()")
_FUNCLINE = re.compile(r"^[A-Za-z_$]")


def _context_name(header: str) -> str | None:
    m = _NAME.search(header)
    return (m.group(1) or m.group(2)) if m else None


def _split_hunk(old_start: int, header: str, body: list[str]):
    """Yield (start, count, funcname_header) for each -U0 sub-hunk of a -U3 hunk."""
    old = old_start  # old line number of the next old-side line
    above: list[str] = []  # old-side lines seen so far in this hunk (nearest last)
    i = 0
    while i < len(body):
        ln = body[i]
        if ln.startswith(" ") or ln == "":
            above.append(ln[1:] if ln else "")
            old += 1
            i += 1
            continue
        if ln.startswith("\\"):
            i += 1
            continue
        # a run of changes
        first_old = old
        dels = 0
        j = i
        while j < len(body) and (body[j].startswith("+") or body[j].startswith("-") or body[j].startswith("\\")):
            if body[j].startswith("-"):
                dels += 1
            j += 1
        start = first_old if dels else first_old - 1
        fh = next((a for a in reversed(above) if _FUNCLINE.match(a)), None)
        yield start, dels, (fh if fh is not None else header)
        for k in range(i, j):
            if body[k].startswith("-"):
                above.append(body[k][1:])
        old += dels
        i = j


def parse(patch: str):
    """{path: [(start, count, header), ...]}, plus added/deleted counts per path."""
    out: dict[str, dict] = {}
    cur = None
    lines = patch.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("diff --git "):
            cur = None
            i += 1
            continue
        if ln.startswith("--- "):
            old = ln[4:].removeprefix("a/")
            new = lines[i + 1][4:].removeprefix("b/") if i + 1 < len(lines) and lines[i + 1].startswith("+++ ") else None
            path = new if new and new != "/dev/null" else old
            cur = out.setdefault(path, {"hunks": [], "added": 0, "deleted": 0, "deleted_file": new == "/dev/null"})
            i += 2
            continue
        m = _HUNK.match(ln)
        if m and cur is not None:
            o_start, o_cnt, n_start, n_cnt = int(m.group(1)), int(m.group(2) or 1), int(m.group(3)), int(m.group(4) or 1)
            body = []
            i += 1
            o_seen = n_seen = 0
            while i < len(lines) and (o_seen < o_cnt or n_seen < n_cnt or (i < len(lines) and lines[i].startswith("\\"))):
                b = lines[i]
                if b.startswith("\\"):
                    body.append(b)
                elif b.startswith("+"):
                    n_seen += 1
                    body.append(b)
                    cur["added"] += 1
                elif b.startswith("-"):
                    o_seen += 1
                    body.append(b)
                    cur["deleted"] += 1
                else:
                    o_seen += 1
                    n_seen += 1
                    body.append(b if b else " ")
                i += 1
            cur["hunks"].extend(_split_hunk(o_start, m.group(5), body))
            continue
        i += 1
    return out


def features(patch: str, test_patch: str = "", test_files: set[str] | None = None) -> dict:
    files = hunks = spread = added = deleted = 0
    names: set[str] = set()
    tests = test_files or set()
    for path, f in parse(patch).items():
        if path in tests or DOCS.search(path):
            continue
        files += 1
        added += f["added"]
        deleted += f["deleted"]
        if f["deleted_file"]:
            continue  # tier.py does not count hunks of a deleted file
        last_end = None
        for start, count, header in f["hunks"]:
            hunks += 1
            if last_end is not None:
                spread = max(spread, start - last_end)
            last_end = start + count
            n = _context_name(header)
            if n:
                names.add(n)
    named = bool(names) and bool(test_patch) and any(re.search(rf"\b{re.escape(n)}\b", test_patch) for n in names)
    return {"files": files, "hunks": hunks, "spread": spread, "functions": max(len(names), 1 if hunks else 0),
            "named": int(named), "added": added, "deleted": deleted}


def tier(f: dict) -> str:
    """tier.py's hand-set rules, for comparison."""
    if f["files"] >= 3 or f["hunks"] >= 6 or f["spread"] >= 200 or f["functions"] >= 4:
        return "hard"
    if f["files"] <= 1 and f["hunks"] <= 2 and f["functions"] <= 1 and f["named"]:
        return "easy"
    return "medium"
