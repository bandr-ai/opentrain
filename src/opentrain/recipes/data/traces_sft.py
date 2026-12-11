"""Any agent's trace as training examples for the trained model's own tools (recipe ``data/traces``).

The trained model works through the direct runtime's five tools (``bash``, ``read_file``,
``write_file``, ``edit_file``, ``finish``), so a trace from Claude Code, Codex or any other agent is
translated into them: a shell call stays a shell call, Read/Edit/Write map one to one, a search
becomes the ``rg`` command that finds the same thing, and an apply_patch becomes the edits it makes.
A subagent's work is inlined where it was started, as the model's own steps (``inline_subagents``).
A step that cannot be expressed in those tools (a web search, an MCP tool whose result the rest of
the request uses) cannot be learned from, so the request it belongs to is left out, with the reason,
rather than trained with a hole in it.

One example per request: the person's prompt, then the agent's work until the next prompt, ended
with ``finish``. Paths become relative to the repository, outputs are clipped as the runtime clips
them, and timing is dropped, so the example is what the model will see when it is served.
"""

from __future__ import annotations

import json
import os
import re
import shlex
from dataclasses import replace
from typing import Any

from opentrain.data.traces import Step, ToolUse, Trace
from opentrain.evals.runtime.direct import clip

Example = dict[str, Any]


class Skip(ValueError):
    """A request that cannot become an example; the message is the reason."""


# Harness bookkeeping, not work: finding tools, waiting on background jobs, plans. Left out of the
# example (call and result) instead of costing the whole request.
BOOKKEEPING = re.compile(r"^(ToolSearch|TodoWrite|TodoRead|TaskStop|TaskOutput|TaskList|TaskGet|TaskCreate|TaskUpdate|"
                         r"BashOutput|KillShell|KillBash|Monitor|ScheduleWakeup|update_plan|sleep|wait|"
                         r"mcp__.*(background_wait|task_status|thread_wait))$")


SUPPORTED = ("shell", "read", "write", "edit", "patch", "search", "web")

# A reply that reaches outside its repository (the home folder, temp folders, a sibling repo) or uses a
# Mac-only command. The trained model runs in a container with one repo at its working directory, so such
# replies stay as context (the rest of the session needs them) but are not trained: trained on, the model
# learned to go looking for this machine's folders inside the container.
OUTSIDE = re.compile(r"(?<![\w.])~(?:/|(?![\w.-]))|/Users/|/home/|/private/|/var/folders|/opt/homebrew|"
                     r"\b(?:osascript|pbcopy|pbpaste|launchctl|screencapture|brew|mdfind)\b")
_UP = re.compile(r"(?<![\w.-])(\.\.(?:/[^\s'\";|&)]*)?)")
_CD_IN = re.compile(r"(?:^|&&|;|\|\|)\s*cd\s+(['\"]?)([^\s'\";|&]+)\1")


def _escapes(command: str) -> bool:
    """Whether a ``../`` path climbs out of the repository, read against the ``cd`` before it in the same
    command (``cd web/src && grep .. -r`` stays inside; ``ls ../other-repo`` from the root does not)."""
    here = "."
    for part in re.split(r"(&&|;|\|\|)", command):
        cd = _CD_IN.search(part)
        if cd:
            here = os.path.normpath(os.path.join(here, cd.group(2)))
            if here == ".." or here.startswith("../"):
                return True
            continue
        for m in _UP.finditer(part):
            target = os.path.normpath(os.path.join(here, m.group(1)))
            if target == ".." or target.startswith("../"):
                return True
    return False


def reaches_outside(message: dict[str, Any]) -> bool:
    """Whether an assistant message's tool calls reach outside the repository: a home, temp or other
    absolute folder (``OUTSIDE``), a ``../`` that climbs out, or a Mac-only command. Its prose is not read:
    mentioning a path in a summary does not send the model anywhere."""
    for call in message.get("tool_calls") or []:
        args = call.get("function", {}).get("arguments")
        try:
            args = json.loads(args) if isinstance(args, str) else (args or {})
        except ValueError:
            args = {"command": str(args)}
        text = json.dumps(args)
        if OUTSIDE.search(text):
            return True
        for key in ("command", "path"):
            if isinstance(args.get(key), str) and _escapes(args[key]):
                return True
    return False


def mask_outside(messages: list[dict[str, Any]]) -> None:
    """Mark the assistant replies that reach outside the repository as context only (``train: false``)."""
    for m in messages:
        if m.get("role") == "assistant" and reaches_outside(m):
            m["train"] = False


def _cut(steps: list[Step]) -> set[int]:
    """The calls (by ``id``) a request can leave out: an MCP tool or another ``other`` call the trained
    model will not have, in a request that otherwise did its work with supported tools. Cutting the call
    and its result keeps the rest of the request instead of losing all of it.

    Not cut (the request is then skipped, as before): a subagent, whose edits would appear from nowhere;
    a web search, whose results inform the work that follows even when no line of them is copied; a
    request whose only work was such calls; and a call whose output the rest of the request reuses (a
    distinctive line of it shows up in a later message or call), since the model would learn to know
    what it never saw."""
    cut: list[tuple[int, ToolUse]] = []
    kept = False
    for i, s in enumerate(steps):
        for t in s.tools:
            if BOOKKEEPING.match(t.name):
                continue
            if t.kind in SUPPORTED:
                kept = True
            elif t.kind == "other":
                cut.append((i, t))
            else:  # a subagent's edits would appear from nowhere; a web search informs what follows
                return set()
    if not cut or not kept:
        return set()
    for i, t in cut:
        lines = {x.strip() for x in (t.output or "").splitlines() if len(x.strip()) >= 24}
        if not lines:
            continue
        later = "\n".join([s.text for s in steps[i + 1:]] +
                          [str(u.args) for s in steps[i:] for u in s.tools if u is not t])
        if any(x in later for x in lines):
            raise Skip(f"reuses the output of {t.name}, which the trained model will not have")
    return {id(t) for _, t in cut}


def work_root(trace: Trace) -> str | None:
    """The repository the trace worked in: its folder's repo, else the repo of the files it edited
    (sessions often start in a scratch folder and edit a repo elsewhere)."""
    from collections import Counter

    from opentrain.data.bench.gitstate import repo_root

    def root_of(path: str | None) -> str | None:
        if not path or not os.path.isabs(path):
            return None
        d = path if os.path.isdir(path) else os.path.dirname(path)
        while d and not os.path.isdir(d):
            d = os.path.dirname(d)
        try:
            return repo_root(d) if d else None
        except Exception:  # noqa: BLE001 - not a repo, or git missing
            return None

    here = root_of(trace.cwd)
    if here:
        return here
    roots = Counter(r for r in (root_of(p) for p in trace.edited_files) if r)
    if roots:
        return roots.most_common(1)[0][0]
    # edits made through the shell (`cd ~/repo && sed -i ...`, heredocs): the folders the commands work in
    roots = Counter(r for r in (root_of(p) for p in shell_paths(trace)) if r)
    if roots:
        return roots.most_common(1)[0][0]
    # a worktree deleted after its branch merged: its history is in the main clone of the same name
    if trace.cwd and not os.path.isdir(trace.cwd):
        from opentrain.data.bench.gitstate import resolve_vanished

        return resolve_vanished(trace.cwd, known_repos())
    return None


_CD = re.compile(r"(?:^|&&|;|\(|\|\|)\s*cd\s+(\"[^\"]+\"|'[^']+'|[^\s;&|)]+)")
_PATH = re.compile(r"(?<![\w.-])((?:~|/)[\w.~/-]{2,})")


def shell_paths(trace: Trace) -> list[str]:
    """Absolute folders and files a trace's shell commands name: ``cd`` targets first, then any path."""
    out: list[str] = []
    for t in trace.tool_uses():
        if t.kind != "shell":
            continue
        cmd = t.args.get("command")
        cmd = " ".join(map(str, cmd)) if isinstance(cmd, list) else cmd
        if not isinstance(cmd, str):
            continue
        for m in _CD.finditer(cmd):
            out.append(os.path.expanduser(m.group(1).strip("\"'")))
        for m in _PATH.finditer(cmd):
            p = os.path.expanduser(m.group(1))
            if not p.startswith(("/dev", "/tmp", "/private/tmp", "/usr", "/bin", "/opt", "/etc")):
                out.append(p)
    return [p for p in out if os.path.isabs(p)]


_KNOWN: list[str] | None = None
_KNOWN_AT = 0.0


def known_repos() -> list[str]:
    """Git repos in the usual places on this machine, for matching a deleted worktree to its main clone.
    Looked up again after ten minutes, so a repo cloned while the server runs is found."""
    global _KNOWN, _KNOWN_AT
    import time

    if _KNOWN is None or time.time() - _KNOWN_AT > 600:
        _KNOWN_AT = time.time()
        from pathlib import Path

        from opentrain.data.bench.gitstate import find_repos

        home = Path(HOME)
        bases = [home, *(home / d for d in ("conductor/repos", "code", "src", "projects", "dev", "repos", "github",
                                            "work", "Developer", "workspace"))]
        _KNOWN = find_repos(bases)
    return _KNOWN


def _rel(path: str, cwd: str | None) -> str:
    if cwd and os.path.isabs(path):
        try:
            rel = os.path.relpath(path, cwd)
        except ValueError:
            raise Skip(f"edits a file on another drive ({path})") from None
        if rel.startswith(".."):
            raise Skip(f"works on a file outside the repository ({path})")
        return rel
    return path


HOME = os.path.expanduser("~")


def relative_command(cmd: str, root: str | None) -> str:
    """A shell command as the trained model should write it: from the repository root. A leading
    ``cd <repo> &&`` goes, paths under the repo become relative, and any other path under the home
    folder starts with ``~``, so the model never learns this machine's folders."""
    if root:
        r = re.escape(root.rstrip("/"))
        cmd = re.sub(rf"^\s*cd\s+(['\"]?){r}/?\1\s*(&&|;)\s*", "", cmd)
        cmd = re.sub(rf"(['\"]?){r}/", r"\1", cmd)
        cmd = re.sub(rf"(?<![\w./-]){r}(?=$|[\s'\";|&)])", ".", cmd)
    return _home(_scratch(cmd))


# A temp folder is a scratch space every box has (pi's container too): an agent's own scratchpad under
# /private/tmp or macOS's per-user /var/folders/.../T/ becomes plain /tmp, and /tmp is not "outside".
_SCRATCH = [(re.compile(r"/private/tmp/claude-\d+/[^/\s'\"]+/[^/\s'\"]+/scratchpad/"), "/tmp/"),
            (re.compile(r"/private/tmp/"), "/tmp/"),
            (re.compile(r"/(?:private/)?var/folders/[^/\s'\"]+/[^/\s'\"]+/T/"), "/tmp/")]


def _scratch(text: str) -> str:
    for pattern, to in _SCRATCH:
        text = pattern.sub(to, text)
    return text


def _home(text: str) -> str:
    """The home folder written as ``~`` (``/Users/me/x`` -> ``~/x``, ``/Users/me`` -> ``~``)."""
    if not HOME or HOME == "/":
        return text
    return re.sub(re.escape(HOME) + r"(?![\w.-])", "~", text)


def _search_command(t: ToolUse) -> str:
    a = t.args
    pattern = a.get("pattern") or a.get("query") or a.get("regex")
    where = a.get("path") or "."
    if t.name.lower() in ("glob", "find", "list_files", "ls") or (pattern is None and a.get("glob")):
        glob = a.get("pattern") or a.get("glob") or "*"
        return f"rg --files {shlex.quote(where)} -g {shlex.quote(glob)}"
    if pattern is None:
        return f"ls {shlex.quote(where)}"
    flags = " -i" if a.get("-i") or a.get("ignore_case") else ""
    glob = f" -g {shlex.quote(a['glob'])}" if a.get("glob") else ""
    mode = " -l" if a.get("output_mode") == "files_with_matches" else " -n"
    return f"rg{mode}{flags}{glob} {shlex.quote(str(pattern))} {shlex.quote(where)}"


_HUNK = re.compile(r"^\*\*\* (Add|Update|Delete) File: (.+)$")


def patch_calls(patch: str) -> list[tuple[str, dict[str, Any]]]:
    """An apply_patch body (``*** Begin Patch`` format) as write_file / edit_file / bash calls."""
    calls: list[tuple[str, dict[str, Any]]] = []
    cur: tuple[str, str] | None = None
    body: list[str] = []

    def flush() -> None:
        if cur is None:
            return
        kind, path = cur
        if kind == "Add":
            calls.append(("write_file", {"path": path, "content": "".join(ln[1:] + "\n" for ln in body
                                                                       if ln.startswith("+"))}))
        elif kind == "Delete":
            calls.append(("bash", {"command": f"rm {shlex.quote(path)}"}))
        else:
            chunks: list[list[str]] = [[]]
            for ln in body:
                if ln.startswith("@@"):
                    chunks.append([])
                elif ln.startswith("*** Move to:"):
                    raise Skip("a patch that renames a file")
                elif ln.startswith(("+", "-", " ")) or ln == "":
                    chunks[-1].append(ln)
            for ch in chunks:
                if not ch:
                    continue
                old = "".join((ln[1:] if ln else "") + "\n" for ln in ch if not ln.startswith("+"))
                new = "".join((ln[1:] if ln else "") + "\n" for ln in ch if not ln.startswith("-"))
                if old == new:
                    continue
                if not old.strip():
                    raise Skip("a patch hunk with no context to anchor it")
                calls.append(("edit_file", {"path": path, "old_string": old.rstrip("\n"),
                                            "new_string": new.rstrip("\n")}))

    for ln in patch.splitlines():
        m = _HUNK.match(ln)
        if m:
            flush()
            cur, body = (m.group(1), m.group(2).strip()), []
        elif ln.startswith("*** End Patch") or ln.startswith("*** Begin Patch"):
            continue
        elif cur is not None:
            body.append(ln)
    flush()
    if not calls:
        raise Skip("a patch with no changes this runtime can make")
    return calls


_PERSISTED = re.compile(r"<persisted-output>\s*Output too large[^\n]*\n(?:\s*Preview[^\n]*\n)?(.*?)</persisted-output>",
                        re.DOTALL)
_LEFTOVERS = [
    re.compile(r"<system-reminder>.*?</system-reminder>\n?", re.DOTALL),
    re.compile(r"^Shell cwd was reset to .*\n?", re.MULTILINE),
]


def clean_output(text: str) -> str:
    """A tool's output without what Claude Code added to it: its notes to the model (``<system-reminder>``,
    "Shell cwd was reset to ..."), and a large output it saved to ``~/.claude/...`` (``<persisted-output>``)
    cut back to the preview the agent saw, the way the trained model's own box cuts long output."""
    text = _PERSISTED.sub(lambda m: m.group(1).rstrip() + "\n... [output cut]", text)
    for p in _LEFTOVERS:
        text = p.sub("", text)
    return text.strip("\n") if text.strip() else text.strip()


_CRASH = re.compile(r"Traceback \(most recent call last\)|command not found|SyntaxError:|Segmentation fault")
_BACKGROUND = re.compile(r"^Command running in background with ID", re.MULTILINE)


def failed_action(t: ToolUse) -> bool:
    """A call that did not do what it was for: an edit, write or read that errored, a call the harness
    refused (``<tool_use_error>``), a command that crashed or was not found, or one Claude Code ran in the
    background (the trained model's box has no background). A test run that fails is not one: running the
    tests to see them fail is part of the work."""
    from opentrain.data.traces.signals import _TEST

    out = t.output or ""
    if "<tool_use_error>" in out or _BACKGROUND.search(out):
        return True
    if t.kind in ("edit", "write", "patch", "read"):
        return bool(t.is_error)
    if t.kind == "shell":
        cmd = t.args.get("command")
        cmd = " ".join(map(str, cmd)) if isinstance(cmd, list) else str(cmd or "")
        code = t.exit_code if t.exit_code is not None else (1 if t.is_error else 0)
        if code in (126, 127):
            return True
        return code != 0 and not _TEST.search(cmd) and bool(_CRASH.search(out))
    return False


# ---------------------------------------------------------------- shell commands as the tools they stand for
#
# Codex (and any agent without a read or write tool) reads with `sed -n`, `cat`, `nl -ba | sed -n` and writes
# with heredocs, `sed -i` and inline scripts. The trained model has read and write tools, and learning the
# shell habit is what sent it poking around instead of fixing things. So a command that is exactly a read or a
# whole-file write becomes that tool; a command that edits files some other way (``sed -i``, ``perl -pi``, a
# script that writes) stays as bash but is never trained, since without the file before the change no exact
# edit can be built; and an inline script that only reads is context too, unless it just prints one file.

_LEAD_CD = re.compile(r"^\s*cd\s+(\"[^\"]+\"|'[^']+'|[^\s;&|]+)\s*&&\s*")
_SAFE_PATH = re.compile(r"^[\w.~/@+-][\w.~/@+,=-]*$")
_SED_RANGE = re.compile(r"^(\d+)(?:,(\d+|\$))?p$")
_NUMBERED_PIPE = re.compile(r"^(?:nl\s+-ba|cat\s+-n)\s+(\S+)\s*\|\s*sed\s+-n\s+(['\"]?)(\d+(?:,(?:\d+|\$))?p)\2\s*$")
_HEREDOC_WRITE = [
    re.compile(r"^cat\s+>\s*(\S+)\s+<<(-?)\s*(['\"]?)(\w+)\3[ \t]*\n(.*?\n)?\4[ \t]*\n?$", re.DOTALL),
    re.compile(r"^cat\s+<<(-?)\s*(['\"]?)(\w+)\2\s*>\s*(\S+)[ \t]*\n(.*?\n)?\3[ \t]*\n?$", re.DOTALL),
]
_PATCH_IN_SHELL = re.compile(r"^(?:apply_patch|applypatch)\s+<<-?\s*(['\"]?)(\w+)\1[ \t]*\n(.*?)\n\2[ \t]*\n?$",
                             re.DOTALL)
_INLINE = re.compile(r"(?:^|[\s;&|(])(?:uv\s+run\s+)?(?:[\w.~/-]*/)?(?:python3?(?:\.\d+)?|node|ruby|perl|bun|deno)\s+"
                     r"(?:-[\w-]+\s+)*(?:-[ce]\b|-\s*<<|<<)")
_SCRIPT_WRITES = re.compile(r"open\([^)\n]*,\s*(?:mode\s*=\s*)?['\"](?:w|a|x|r\+|w\+|a\+)b?['\"]|\.write_text\(|"
                            r"\.write_bytes\(|writeFileSync|\bwriteFile\(|appendFileSync|shutil\.(?:copy\w*|move)\(|"
                            r"os\.(?:remove|rename|replace|unlink)\(|\.unlink\(|\.rename\(|File\.write\(")
_SCRIPT_TARGET = re.compile(r"open\(\s*(?:r?f?)(['\"])([^'\"\n{}]+)\1\s*,\s*(?:mode\s*=\s*)?['\"](?:w|a|x|w\+|a\+)b?['\"]|"
                            r"Path\(\s*(?:r?)(['\"])([^'\"\n{}]+)\3\s*\)\.write_(?:text|bytes)\(")
_IN_PLACE = re.compile(r"\bsed\s+(?:-[a-zA-Z]+\s+)*-[a-zA-Z]*i|\bperl\s+(?:-[a-zA-Z]+\s+)*-[a-zA-Z]*i|\bgit\s+apply\b|"
                       r"\bpatch\s+-p|\bapply_patch\b")
_CAT_TEE = re.compile(r"\bcat\s*>>?\s*(['\"]?)([^\s'\";|&)<]+)\1|\btee\s+(?:-a\s+)?(['\"]?)([^\s'\";|&)<-][^\s'\";|&)<]*)\3")
_REDIRECT = re.compile(r"(?<![\d&<>])>>?\s*(['\"]?)([^\s'\";|&)<]+\.(?:py|pyi|js|jsx|ts|tsx|mjs|cjs|json|toml|ya?ml|md|"
                       r"txt|cfg|ini|sh|go|rs|rb|java|kt|c|h|cc|cpp|hpp|css|scss|html|sql|swift|lua|vue|svelte))\1(?![\w.])")
_HEREDOC_BODY = re.compile(r"<<-?\s*(['\"]?)(\w+)\1([^\n]*)\n.*?\n\s*\2[ \t]*(?=\n|$)", re.DOTALL)


def _strip_heredocs(cmd: str) -> str:
    """A command with its heredoc bodies taken out: what the shell itself runs (a ``>`` inside a Python body
    is a comparison, not a redirect)."""
    return _HEREDOC_BODY.sub(lambda m: "<<" + m.group(2) + m.group(3), cmd)


def shell_writes(cmd: str) -> tuple[bool, list[str] | None]:
    """Whether a shell command writes files other than through a translatable form, and where: the targets it
    names (``cat > f``, ``tee f``, ``> f.py``, a script's ``open('f', 'w')``), or None when it cannot be told
    (``sed -i``, ``git apply``, a script writing to a computed path)."""
    outer = _strip_heredocs(cmd)
    if _IN_PLACE.search(outer):
        return True, None
    targets: list[str] = [m.group(2) or m.group(4) for m in _CAT_TEE.finditer(outer)]
    targets += [m.group(2) for m in _REDIRECT.finditer(outer)]
    writes = bool(targets)
    if _INLINE.search(cmd) and _SCRIPT_WRITES.search(cmd):
        named = [m.group(2) or m.group(4) for m in _SCRIPT_TARGET.finditer(cmd)]
        if len(named) < len(_SCRIPT_WRITES.findall(cmd)):
            return True, None
        targets += named
        writes = True
    return writes, targets if writes else []


_PRINT_ONE_FILE = re.compile(
    r"^(?:\s*(?:import\s+pathlib|from\s+pathlib\s+import\s+Path)\s*\n)*\s*print\(\s*(?:"
    r"(?:pathlib\.)?Path\(\s*(['\"])(?P<a>[^'\"\n]+)\1\s*\)\.read_text\([^)]*\)|"
    r"open\(\s*(['\"])(?P<b>[^'\"\n]+)\3\s*(?:,\s*['\"]r['\"])?\s*\)\.read\(\))\s*(?:,\s*end\s*=\s*['\"]['\"])?\s*\)\s*$")
_PY_SCRIPT = [re.compile(r"^python3?(?:\.\d+)?\s+-\s*<<-?\s*(['\"]?)(\w+)\1[ \t]*\n(.*?)\n\2[ \t]*\n?$", re.DOTALL),
              re.compile(r"^python3?(?:\.\d+)?\s+-c\s+(['\"])(.*)\1\s*$", re.DOTALL)]
_NUM_PREFIX = re.compile(r"^ *\d+(?:\t|→)", re.MULTILINE)


def strip_line_numbers(text: str) -> str:
    """``cat -n`` / ``nl -ba`` output (and Claude Code's Read, ``   12→line``) as the file's own lines: pi's
    read returns the text without numbers. Left alone unless every non-empty line carries a number."""
    lines = text.split("\n")
    body = [ln for ln in lines if ln.strip() and not ln.startswith(("... [", "[..."))]
    if not body or not all(_NUM_PREFIX.match(ln) for ln in body):
        return text
    return "\n".join(_NUM_PREFIX.sub("", ln, count=1) for ln in lines)


def _plain_path(token: str) -> bool:
    return bool(_SAFE_PATH.match(token)) and not token.startswith("-")


def _shell_read(cmd: str) -> tuple[str, int | None, int | None, bool] | None:
    """A command that is exactly a read of one file: (path, offset, limit, numbered output), 1-based like pi's
    read. ``cat f``, ``cat -n f``, ``nl -ba f``, ``head [-n] N f``, ``sed -n 'a,bp' f``, ``nl -ba f | sed -n
    'a,bp'``. ``tail`` is not: where its lines start depends on a length the log never recorded."""
    m = _NUMBERED_PIPE.match(cmd)
    if m:
        if not _plain_path(m.group(1)):
            return None
        rng = _SED_RANGE.match(m.group(3))
        return (m.group(1), *_range(rng), True) if rng else None
    if any(c in re.sub(r"'\d+,\$p'", "", cmd) for c in "|;&<>$`*?\n(){}"):
        return None
    try:
        tok = shlex.split(cmd)
    except ValueError:
        return None
    if not tok or not _plain_path(tok[-1]):
        return None
    path, head = tok[-1], tok[:-1]
    if head == ["cat"]:
        return path, None, None, False
    if head in (["cat", "-n"], ["nl", "-ba"]):
        return path, None, None, True
    if head and head[0] == "head":
        rest = head[1:]
        if not rest:
            return path, None, 10, False
        if rest[0] == "-n" and len(rest) == 2:
            n = rest[1]
        elif len(rest) == 1 and rest[0].startswith("-n"):
            n = rest[0][2:]
        elif len(rest) == 1 and rest[0].startswith("-"):
            n = rest[0][1:]
        else:
            return None
        return (path, None, int(n), False) if n.isdigit() and int(n) > 0 else None
    if len(head) == 3 and head[:2] == ["sed", "-n"]:
        rng = _SED_RANGE.match(head[2])
        return (path, *_range(rng), False) if rng else None
    return None


def _range(m: re.Match[str]) -> tuple[int | None, int | None]:
    a = int(m.group(1))
    b = m.group(2)
    if b is None:
        return (a if a > 1 else None), 1
    if b == "$":
        return (a if a > 1 else None), None
    lim = int(b) - a + 1
    return (a if a > 1 else None), max(lim, 1)


def _shell_write(cmd: str) -> tuple[str, str] | None:
    """``cat > f <<'EOF' ... EOF`` (or ``cat <<'EOF' > f``) and nothing else: (path, content). An unquoted
    delimiter whose body the shell would expand (``$``, backticks, backslashes) is not a faithful write."""
    for i, rx in enumerate(_HEREDOC_WRITE):
        m = rx.match(cmd)
        if not m:
            continue
        if i == 0:
            path, dash, quote, body = m.group(1), m.group(2), m.group(3), m.group(5) or ""
        else:
            dash, quote, path, body = m.group(1), m.group(2), m.group(4), m.group(5) or ""
        path = path.strip("\"'")
        if dash or not _plain_path(path) or (not quote and re.search(r"[$`\\]", body)):
            return None
        return path, body
    return None


def _py_reads_one_file(cmd: str) -> str | None:
    """An inline Python script that only prints one file (``print(Path(p).read_text())``): that path."""
    for i, rx in enumerate(_PY_SCRIPT):
        m = rx.match(cmd)
        if m:
            body = m.group(3) if i == 0 else m.group(2)
            p = _PRINT_ONE_FILE.match(body.strip())
            if p:
                return p.group("a") or p.group("b")
    return None


def shell_kind(cmd: str) -> tuple[str, dict[str, Any] | None]:
    """What a shell command does, for training: ``read`` / ``write`` (a faithful read_file / write_file, with
    its arguments), ``patch`` (an apply_patch heredoc), ``edit`` (writes files some other way: kept as bash,
    never trained, counts as a code change), ``script`` (an inline script: kept as bash, never trained) or
    ``bash`` (anything else: stays a trained shell call)."""
    body = cmd.strip()
    base = None
    m = _LEAD_CD.match(body)
    if m:
        base, body = m.group(1).strip("\"'"), body[m.end():].strip()
    p = _PATCH_IN_SHELL.match(body)
    if p:
        return "patch", {"patch": p.group(3), "base": base}
    w = _shell_write(body)
    if w:
        return "write", {"path": w[0], "content": w[1], "base": base}
    r = _shell_read(body)
    if r:
        return "read", {"path": r[0], "offset": r[1], "limit": r[2], "numbered": r[3], "base": base}
    one = _py_reads_one_file(body)
    if one:
        return "read", {"path": one, "offset": None, "limit": None, "numbered": False, "py": True, "base": base}
    writes, targets = shell_writes(cmd)
    if writes:
        return "edit", {"targets": targets, "base": base}
    if _INLINE.search(cmd):
        return "script", None
    return "bash", None


def _shell_path(path: str, base: str | None, t: ToolUse, cwd: str | None) -> str | None:
    """A path a shell command named, relative to the repository, or None when it cannot be placed inside it."""
    if not cwd:
        return None
    path = os.path.expanduser(path)
    if not os.path.isabs(path):
        wd = t.args.get("workdir") or t.args.get("cwd")
        start = wd if isinstance(wd, str) and os.path.isabs(wd) else cwd
        if base:
            start = os.path.join(start, os.path.expanduser(base))
        path = os.path.join(start, path)
    try:
        rel = _rel(os.path.normpath(path), cwd)
    except Skip:
        return None
    return None if rel in (".", "") else rel


def _outside(target: str, base: str | None, t: ToolUse, cwd: str | None) -> bool:
    """Whether a file a shell command writes is outside the repository (a scratch file, ``$TMP/x``)."""
    if target.startswith("$") or target.startswith(("/tmp/", "/private/", "/var/", "/dev/")):
        return True
    path = os.path.expanduser(target)
    if not os.path.isabs(path) and not (base and os.path.isabs(os.path.expanduser(base))):
        return False  # relative to the working folder: in the repository
    return cwd is not None and _shell_path(target, base, t, cwd) is None


def translate_call(t: ToolUse, cwd: str | None) -> tuple[list[tuple[str, dict[str, Any], str]], str]:
    """(tool, arguments, result) for the runtime, for one tool use of any agent, and how it was carried:
    ``tool`` (the agent's own tool, mapped), ``bash``, ``read`` / ``write`` / ``patch`` (a shell command
    turned into that tool), or ``edit`` / ``script`` (a shell command kept as bash that must not be trained:
    ``UNTRAINED``)."""
    out = _home(clip(clean_output(t.output or "")))
    if t.kind == "shell":
        cmd = t.args.get("command")
        cmd = " ".join(map(str, cmd)) if isinstance(cmd, list) else cmd
        if not isinstance(cmd, str) or not cmd.strip():
            raise Skip("a shell call with no command")
        code = t.exit_code if t.exit_code is not None else (1 if t.is_error else 0)
        how, a = shell_kind(cmd)
        if how in ("read", "write", "patch") and a is not None and code == 0 and not t.is_error:
            if how == "patch":
                try:
                    calls = patch_calls(a["patch"])
                    calls = [(n, {**x, "path": _shell_path(x["path"], a["base"], t, cwd) or "\0"} if "path" in x else x)
                             for n, x in calls]
                except Skip:
                    calls = []
                if calls and all(x.get("path") != "\0" for _, x in calls):
                    return [(n, x, out or "done") for n, x in calls], "patch"
                how = "edit"
            else:
                path = _shell_path(a["path"], a["base"], t, cwd)
                if path and how == "write":
                    return [("write_file", {"path": path, "content": a["content"]}, "written")], "write"
                if path and how == "read":
                    text = strip_line_numbers(out) if a["numbered"] else out
                    if a.get("py") and text.endswith("\n"):
                        text = text[:-1]
                    args = {"path": path, **{k: a[k] for k in ("offset", "limit") if a[k] is not None}}
                    return [("read_file", args, text)], "read"
                if how == "write":
                    how, a = "edit", {"targets": [a["path"]], "base": a["base"]}
                else:
                    how = "bash"
        elif how in ("read", "patch", "write"):  # the command failed: kept as the bash call it was
            if how == "write":
                how, a = "edit", {"targets": [a["path"]], "base": a["base"]}
            else:
                how = "edit" if how == "patch" else "bash"
        if how == "edit" and a and a.get("targets") is not None and all(
                _outside(x, a.get("base"), t, cwd) for x in a["targets"]):
            # writes only scratch files outside the repository: not a code change. An inline script stays
            # context; another command (a test run saving its log to /tmp) is ordinary bash.
            how = "script" if _INLINE.search(cmd) else "bash"
        return [("bash", {"command": relative_command(cmd, cwd)}, f"exit code {code}\n{out}")], how
    return translate(t, cwd), "tool"


UNTRAINED = ("edit", "script")
"""How a shell call was carried (``translate_call``) when the reply making it must stay context only."""
CHANGES = ("write", "patch", "edit")
"""Shell calls that change files (``translate_call``): code changes even when made through the shell."""


def translate(t: ToolUse, cwd: str | None) -> list[tuple[str, dict[str, Any], str]]:
    """(tool, arguments, result) for the runtime, for one tool use of any agent."""
    if t.kind == "shell":
        return translate_call(t, cwd)[0]
    out = _home(clip(clean_output(t.output or "")))
    if t.kind == "read":
        args = {"path": _rel(str(t.args.get("path") or ""), cwd)}
        for k in ("offset", "limit"):
            if isinstance(t.args.get(k), int):
                args[k] = t.args[k]
        return [("read_file", args, strip_line_numbers(out))]
    if t.kind == "write":
        return [("write_file", {"path": _rel(str(t.args.get("path") or ""), cwd),
                                "content": str(t.args.get("content") or "")}, out or "written")]
    if t.kind == "edit":
        old, new = t.args.get("old"), t.args.get("new")
        if not isinstance(old, str) or not isinstance(new, str):
            raise Skip(f"an edit ({t.name}) without old and new text")
        return [("edit_file", {"path": _rel(str(t.args.get("path") or ""), cwd), "old_string": old,
                               "new_string": new}, out or "edited")]
    if t.kind == "patch":
        calls = patch_calls(str(t.args.get("patch") or ""))
        res = out or "done"
        return [(n, {**a, "path": _rel(a["path"], cwd)} if "path" in a else a, res) for n, a in calls]
    if t.kind == "search":
        return [("bash", {"command": relative_command(_search_command(t), cwd)},
                 f"exit code {0 if not t.is_error else 1}\n{out}")]
    if t.kind == "web":
        return [web_call(t)]
    raise Skip(f"uses {t.name} ({t.kind}), which the trained model will not have")


_LINKS = re.compile(r"Links:\s*(\[.*?\])\s*(?:\n|$)", re.DOTALL)


def web_call(t: ToolUse) -> tuple[str, dict[str, Any], str]:
    """A web search or page fetch as the ``websearch`` / ``webfetch`` command the student's box provides (pi has
    no web tool; its author's convention is a script called through bash). A search's result is printed the
    way the command prints it: one numbered title and link per line, then any summary the agent saw. A call
    whose result the log never recorded (Codex often does not) cannot be replayed."""
    out = (t.output or "").strip()
    if not out:
        raise Skip(f"a web call ({t.name}) whose result was not recorded")
    q, url = t.args.get("query"), t.args.get("url")
    if isinstance(q, str) and q.strip():
        lines: list[str] = []
        rest = out
        m = _LINKS.search(out)
        if m:
            try:
                links = json.loads(m.group(1))
            except json.JSONDecodeError:
                links = []
            lines = [f"{i}. {x.get('title', '').strip()}\n   {x.get('url', '')}" for i, x in enumerate(links, 1)
                     if isinstance(x, dict) and x.get("url")]
            rest = out[m.end():].strip()
        rest = re.sub(r"^Web search results for query:.*\n?", "", rest).strip()
        body = "\n".join(lines) + ("\n\n" + rest if rest else "")
        return ("bash", {"command": f"websearch {shlex.quote(q.strip())}"}, f"exit code 0\n{clip(body or out)}")
    if isinstance(url, str) and url.strip():
        return ("bash", {"command": f"webfetch {shlex.quote(url.strip())}"}, f"exit code 0\n{clip(out)}")
    raise Skip(f"a web call ({t.name}) with neither a query nor a url")


def requests(trace: Trace) -> list[tuple[str, list[Step]]]:
    """Each prompt the person typed, with the agent's main-loop steps until the next one, and each
    subagent's steps inlined where the main loop started it (``inline_subagents``)."""
    out: list[tuple[str, list[Step]]] = []
    from opentrain.data.traces.signals import INTERRUPTED

    subs: dict[str, list[Step]] = {}
    for s in trace.steps:
        if s.source == "agent" and s.sidechain and s.agent_id:
            subs.setdefault(s.agent_id, []).append(s)
    for s in trace.steps:
        if s.source == "user" and s.text.strip():
            if INTERRUPTED.search(s.text.strip()):
                continue  # "[Request interrupted by user]" ends a request; it is not one
            out.append((s.text.strip(), []))
        elif s.source == "agent" and not s.sidechain and out:
            out[-1][1].extend(inline_subagents(s, subs))
    return out


def inline_subagents(step: Step, subs: dict[str, list[Step]]) -> list[Step]:
    """A main-loop step with its subagent calls replaced by the subagents' own steps, as if the main
    agent had done that work itself: the trained model has no subagents, but it has the same tools.

    Each subagent's steps go in one after another, in the order the calls were made (parallel ones are
    serialized); its last message, the report the main agent read, becomes the model's own text. The
    step's text is dropped when the step did nothing but start subagents ("I'll spawn two agents..."
    describes a tool the model does not have). A call whose subagent log is missing stays, so the
    request is still skipped for it."""
    calls = [t for t in step.tools if t.kind == "task" and t.args.get("agent_id") in subs]
    if not calls:
        return [step]
    rest = [t for t in step.tools if t not in calls]
    only_spawned = not [t for t in rest if not BOOKKEEPING.match(t.name)]
    out: list[Step] = []
    if rest or (step.text.strip() and not only_spawned):
        out.append(replace(step, tools=rest, text="" if only_spawned else step.text))
    for t in calls:
        out.extend(replace(s, sidechain=False) for s in subs[str(t.args["agent_id"])])
    return out


def _canonical(name: str, args: dict[str, Any], result: str) -> tuple[str, dict[str, Any], str, int | None]:
    """A runtime-format call back to its kind (shell, read, write, edit), output and exit code."""
    if name == "bash":
        m = re.match(r"exit code (-?\d+)\n", result)
        return "shell", {"command": args["command"]}, result[m.end():] if m else result, int(m.group(1)) if m else None
    if name == "read_file":
        return "read", args, result, None
    if name == "write_file":
        return "write", {"path": args["path"], "content": args["content"]}, result, None
    if name == "edit_file":
        return "edit", {"path": args["path"], "old": args["old_string"], "new": args["new_string"]}, result, None
    raise Skip(f"uses {name}, which the trained model will not have")


def example(prompt: str, steps: list[Step], cwd: str | None, scaffold: str | None = None) -> Example:
    """One request as a chat example in the format of the agent the model will run in (pi by default:
    ``opentrain.recipes.scaffolds``), or ``Skip`` with the reason."""
    from opentrain.recipes.scaffolds import get

    sc = get(scaffold) if scaffold else get()
    msgs: list[dict[str, Any]] = [{"role": "system", "content": sc.system()}, sc.user(_home(prompt))]
    n = 0
    last_text = ""
    cut = _cut(steps)
    for s in steps:
        if not s.tools:
            if s.text.strip():
                last_text = s.text.strip()
            continue
        calls, results = [], []
        failed = False
        for t in s.tools:
            if BOOKKEEPING.match(t.name) or id(t) in cut:
                continue
            failed = failed or failed_action(t)
            translated, how = translate_call(t, cwd)
            failed = failed or how in UNTRAINED
            for name, args, result in translated:
                kind, cargs, out, code = _canonical(name, args, result)
                tool, targs = sc.call(kind, cargs)
                cid = f"call_{n}" if sc.name == "pi" else f"call_{n + 1}"
                n += 1
                calls.append({"id": cid, "type": "function", "function": {"name": tool, "arguments": sc.arguments(targs)}})
                results.append({"role": "tool", "tool_call_id": cid, "content": sc.result(kind, targs, out, code)})
        if not calls:
            if s.text.strip():
                last_text = s.text.strip()
            continue
        msgs.append({"role": "assistant", "content": _home(s.text.strip()), "tool_calls": calls,
                     **({"train": False} if failed else {})})
        msgs.extend(results)
    if n == 0:
        raise Skip("a reply with no tool use (a question or a chat)")
    summary = _home((last_text.splitlines() or ["done"])[0][:200])
    msgs.append(sc.finish(summary if sc.name != "pi" else _home(last_text[:2000]) or "Done.", n + 1))
    mask_outside(msgs)
    return {"messages": msgs, "tools": sc.tools, "scaffold": sc.name, "invented_ending": not bool(last_text)}


def request_info(trace: Trace) -> list[dict[str, Any]]:
    """For each request (in ``requests`` order): when the person asked, and their next message (the reply
    to the agent's work, clipped; empty when the session ended there)."""
    from opentrain.data.traces.signals import INTERRUPTED

    texts: list[tuple[str, Any]] = [(s.text.strip(), s.at) for s in trace.steps if s.source == "user" and s.text.strip()]
    out: list[dict[str, Any]] = []
    for i, (text, at) in enumerate(texts):
        if INTERRUPTED.search(text):
            continue
        nxt = next((t for t, _ in texts[i + 1:] if not INTERRUPTED.search(t)), "")
        out.append({"at": at.isoformat() if at else "", "next": _home(nxt[:800])})
    return out


def _added(steps: list[Step]) -> set[str]:
    """The meaningful lines a request's edits added (to tell whether a later edit builds on them)."""
    out: set[str] = set()
    for s in steps:
        for t in s.tools:
            if t.kind == "edit":
                new = str(t.args.get("new") or "")
                old = {x.strip() for x in str(t.args.get("old") or "").splitlines()}
                out.update(x.strip() for x in new.splitlines() if len(x.strip()) >= 8 and x.strip() not in old)
            elif t.kind == "write":
                out.update(x.strip() for x in str(t.args.get("content") or "").splitlines() if len(x.strip()) >= 8)
            elif t.kind == "patch":
                out.update(x[1:].strip() for x in str(t.args.get("patch") or "").splitlines()
                           if x.startswith("+") and not x.startswith("+++") and len(x[1:].strip()) >= 8)
    return out


def _relies_on(steps: list[Step], lines: set[str]) -> bool:
    """Does any edit in ``steps`` replace text that ``lines`` (another request's additions) put there?"""
    if not lines:
        return False
    for s in steps:
        for t in s.tools:
            olds: list[str] = []
            if t.kind == "edit":
                olds = str(t.args.get("old") or "").splitlines()
            elif t.kind == "patch":
                olds = [x[1:] for x in str(t.args.get("patch") or "").splitlines() if x.startswith("-") and not x.startswith("---")]
            if any(x.strip() in lines for x in olds):
                return True
    return False


def repair(trace: Trace, reqs: list[tuple[str, list[Step]]], ends: list[dict[str, Any]], i: int, root: str | None,
           scaffold: str | None = None) -> Example:
    """Request ``i`` got a correction and request ``i + 1`` then did it right: one example of the original
    request with the path that worked, the wrong turn and the correction cut out. ``Skip`` when that would
    not be a faithful example (the fix rewrites what the wrong turn added, or the fix did not end well)."""
    if i + 1 >= len(reqs) or i + 1 >= len(ends):
        raise Skip("no follow-up request")
    if not (ends[i].get("pushback") and not ends[i].get("interrupted")):
        raise Skip("not corrected")
    fix = ends[i + 1]
    if not fix.get("ended_well"):
        raise Skip("the follow-up did not end well either")
    if _relies_on(reqs[i + 1][1], _added(reqs[i][1])):
        raise Skip("the fix edits what the wrong turn added, so it would not apply to the original code")
    return example(reqs[i][0], reqs[i + 1][1], root, scaffold)


def examples(trace: Trace, *, edits_only: bool = True, scaffold: str | None = None
             ) -> tuple[list[Example], list[dict[str, str]]]:
    """Every usable request of a trace as an example, and why each other one was left out. A request the
    person corrected, whose follow-up then got it right, also gives a repaired example (``meta.repaired``)."""
    good: list[Example] = []
    skipped: list[dict[str, str]] = []
    from opentrain.data.traces import changes_files
    from opentrain.data.traces.signals import outcomes

    in_repo = work_root(trace)
    root = in_repo or trace.cwd
    ends = outcomes(trace)
    reqs = requests(trace)
    info = request_info(trace)
    for i, (prompt, steps) in enumerate(reqs):
        where = {"trace": trace.trace_id, "agent": trace.agent, "request": str(i)}
        at = info[i] if i < len(info) else {}
        common = {"cwd": root or "", "in_repo": bool(in_repo), "at": trace.started_at.isoformat() if trace.started_at else "",
                  "request_at": at.get("at") or "", "next_prompt": at.get("next") or "",
                  "subagents": len({s.agent_id for s in steps if s.agent_id})}
        if edits_only and not any(changes_files(t) for s in steps for t in s.tools):
            skipped.append({**where, "reason": "changed no code"})
        else:
            try:
                ex = example(prompt, steps, root, scaffold)
            except Skip as exc:
                skipped.append({**where, "reason": str(exc)})
            else:
                ex["meta"] = {**where, **common, "outcome": ends[i] if i < len(ends) else {}}
                good.append(ex)
        if i < len(ends) and ends[i].get("pushback") and any(changes_files(t) for s in steps for t in s.tools):
            try:
                ex = repair(trace, reqs, ends, i, root, scaffold)
            except Skip as exc:
                skipped.append({**where, "reason": f"repair: {exc}"})
                continue
            nxt = info[i + 1] if i + 1 < len(info) else {}
            ex["meta"] = {**where, **common, "next_prompt": nxt.get("next") or "",
                          "outcome": {**ends[i + 1], "pushback": False},
                          "repaired": {"fix_request": i + 1, "correction": _home((at.get("next") or "")[:300])}}
            good.append(ex)
    return good, skipped


_BOILERPLATE = re.compile(
    r"<(runtime_info|pull_request_linking|system-reminder)\b[^>]*>.*?</\1>", re.DOTALL)


def clean_prompt(text: str) -> str:
    return _BOILERPLATE.sub("", text).strip()



def request_tag(prompt: str, steps: list[Step]) -> str:
    from opentrain.data.traces import changes_files

    tools = [t for step in steps for t in step.tools if not BOOKKEEPING.match(t.name)]
    edits = [i for i, t in enumerate(tools) if changes_files(t)]
    if edits and any(t.kind == "shell" and t.exit_code == 0 and
                     re.search(r"pytest|npm test|cargo test|go test|ruff|mypy", str(t.args.get("command", "")))
                     for t in tools[edits[-1] + 1:]):
        return "fix"
    if not edits and re.search(r"monitor|keep checking|watch|progress|status", prompt, re.I):
        return "monitor"
    return "investigate" if tools else "chat"


def _render_request(trace: Trace, i: int, prompt: str, steps: list[Step], root: str | None, sc: Any
                    ) -> tuple[list[dict[str, Any]], list[ToolUse], list[tuple[ToolUse, str]]]:
    """One request as the scaffold's messages (the user's prompt, then the agent's turns and results), the
    tool uses it kept, and how each was carried (``translate_call``). ``Skip`` when it cannot be expressed.
    A reply with a failed action, an untranslatable shell edit or an inline script is context only; so is
    every reply when no call recorded any output, and a reply that reaches outside the repository."""
    part = [sc.user(_home(prompt))]
    pending: list[str] = []
    carried: list[tuple[ToolUse, str]] = []
    cut = _cut(steps)
    for step in steps:
        text = step.text.strip()
        # Cursor may log a vendor's reasoning summary as an ordinary message.
        if trace.agent == "cursor" and re.match(r"^\*\*[^*]+\*\*\s+I['’]m (?:focused|thinking)", text):
            text = ""
        if text:
            pending.append(_home(text))
        calls, results = [], []
        failed = False
        for tool in step.tools:
            if BOOKKEEPING.match(tool.name) or id(tool) in cut:
                continue
            failed = failed or failed_action(tool)
            translated, how = translate_call(tool, root)
            carried.append((tool, how))
            failed = failed or how in UNTRAINED
            for name, args, result in translated:
                kind, cargs, output, code = _canonical(name, args, result)
                name, args = sc.call(kind, cargs)
                cid = f"request_{i}_call_{len(part)}_{len(calls)}"
                calls.append({"id": cid, "type": "function", "function": {
                    "name": name, "arguments": sc.arguments(args)}})
                results.append({"role": "tool", "tool_call_id": cid,
                                "content": sc.result(kind, args, output, code)})
        if calls:
            part.append({"role": "assistant", "content": "\n\n".join(pending), "tool_calls": calls,
                         **({"train": False} if failed else {})})
            part.extend(results)
            pending = []
    if pending:
        part.append({"role": "assistant", "content": "\n\n".join(pending)})
    tools = [t for step in steps for t in step.tools if not BOOKKEEPING.match(t.name) and id(t) not in cut]
    empty = bool(tools) and all(not (t.output or "").strip() or (t.output or "").strip() == "(no output)"
                                for t in tools)
    if empty:
        for m in part:
            if m["role"] == "assistant":
                m["train"] = False
    mask_outside(part)
    return part, tools, carried


def session_examples(trace: Trace, scaffold: str | None = None) -> list[Example]:
    """Replay consecutive supported requests, without manufacturing an ending.

    Unsupported requests are hard boundaries: subsequent work must not train against a history
    with missing actions. Request offsets are exclusive and include the user's message.

    Not what training uses by default any more: ``episode_examples`` (one standalone request per row).
    """
    from opentrain.data.traces import changes_files
    from opentrain.data.traces.signals import outcomes
    from opentrain.recipes.scaffolds import get

    sc = get(scaffold) if scaffold else get()
    in_repo = work_root(trace)
    root = in_repo or trace.cwd
    info = request_info(trace)
    ends = outcomes(trace)
    rows: list[Example] = []
    messages: list[dict[str, Any]] = []
    spans: list[dict[str, Any]] = []

    def flush() -> None:
        nonlocal messages, spans
        if any(m.get("role") == "assistant" for m in messages):
            rows.append({"messages": [{"role": "system", "content": sc.system()}, *messages],
                         "tools": sc.tools, "scaffold": sc.name,
                         "meta": {"kind": "session", "trace": trace.trace_id, "agent": trace.agent,
                                  "repo": root or "", "in_repo": bool(in_repo),
                                  "edits": any(r["edits"] for r in spans),
                                  "requests": spans}})
        messages, spans = [], []

    for i, (prompt, steps) in enumerate(requests(trace)):
        prompt = clean_prompt(prompt)
        if not prompt:
            flush()
            continue
        try:
            part, tools, _ = _render_request(trace, i, prompt, steps, root, sc)
        except Skip:
            flush()
            continue
        start = len(messages) + 1
        messages.extend(part)
        spans.append({"request": i, "key": f"{trace.trace_id}:{i}", "start": start,
                      "end": len(messages) + 1, "at": info[i].get("at", "") if i < len(info) else "",
                      "edits": any(changes_files(t) for t in tools), "tag": request_tag(prompt, steps),
                      "subagents": len({s.agent_id for s in steps if s.agent_id}),
                      "outcome": ends[i] if i < len(ends) else {}})
    flush()
    return rows


# ---------------------------------------------------------------- episodes: one standalone request per row

_ACK = re.compile(r"^(?:yes|yeah|yep|yup|ok(?:ay)?|sure|cool|great|nice|perfect|thanks?(?: you)?|ty|lgtm|go(?: ahead)?|"
                  r"do it|do that|do this|please do|proceed|continue|keep going|go on|carry on|next|again|"
                  r"try again|retry|ship it|sounds good|makes sense|agreed|approved?|y|k|done)\b[\s.!,]*", re.I)
_DEICTIC_START = re.compile(r"^(?:yes|yeah|yep|ok(?:ay)?|sure|now|also|and|then|so|but|same|again|great|perfect|"
                            r"cool|nice|thanks|good|alright|right|hmm+|wait|actually|instead|what about|how about|"
                            r"that|this|it|those|these|them|both|all of (?:them|those|these))\b", re.I)
_LEANS_BACK = re.compile(r"\b(?:same (?:for|with|thing|as before|here)|like (?:you|u) (?:said|did|suggested)|"
                         r"as (?:you|u) (?:said|suggested|mentioned|proposed)|(?:you|u) (?:said|mentioned|suggested|"
                         r"proposed)|(?:the|your) (?:above|previous|last|earlier) (?:one|step|change|fix|plan|"
                         r"suggestion|option|answer|message|approach)|that too|those too|this too|it too|"
                         r"do (?:it|that|this|the same)|what (?:you|u) (?:said|proposed|suggested)|option [a-d1-9]\b|"
                         r"(?:the )?(?:first|second|third) (?:one|option)|go with (?:that|this|it|option)|"
                         r"from (?:before|earlier|above)|as (?:before|discussed|planned))\b", re.I)
_CONCRETE = re.compile(r"`[^`]+`|\b[\w-]+/[\w./-]+|\b[\w-]+\.(?:py|js|ts|tsx|jsx|go|rs|md|json|toml|ya?ml|sh|html|css|"
                       r"sql|rb|java|c|h|cpp|txt)\b|\b[a-z]+_[a-z_]+\b|\b[a-z]+[A-Z]\w+\b|https?://|\b[A-Z][a-z]+[A-Z]\w+\b")


def is_followup(prompt: str) -> bool:
    """A prompt that only makes sense after the chat before it: an acknowledgement or "go on" ("yes do it",
    "continue"), a reference back ("same for the tests", "do what you suggested", "option 2"), or a short
    deictic one with nothing concrete in it ("now that too", "fix it"). A standalone example cannot carry the
    earlier chat, so these are left out of episodes. Short prompts that name a file, a path, an identifier or
    a link stand on their own."""
    text = " ".join(prompt.split())
    if not text:
        return True
    concrete = bool(_CONCRETE.search(text))
    m = _ACK.match(text)
    if m and (m.end() == len(text) or (len(text) < 60 and not concrete)):
        return True
    if _LEANS_BACK.search(text) and len(text) < 240:
        return True
    if _DEICTIC_START.match(text) and len(text) < 120 and not concrete:
        return True
    words = re.findall(r"[A-Za-z]{2,}", text)
    return len(text) < 40 and not concrete and len(words) < 6


def work_outcome(carried: list[tuple[ToolUse, str]]) -> dict[str, Any]:
    """How one request's own work ended, from its calls as trained: whether it changed code (shell writes
    and patches included when they succeeded, read-only scripts not), whether it committed after its last
    edit, and the checks after its last edit."""
    from opentrain.data.traces import EDIT_KINDS
    from opentrain.data.traces.signals import _TEST

    changed = committed = False
    checks: str | None = None
    for t, how in carried:
        cmd = t.args.get("command")
        cmd = " ".join(map(str, cmd)) if isinstance(cmd, list) else (cmd or "")
        ok = not (t.is_error or t.exit_code not in (None, 0))
        if (t.kind in EDIT_KINDS and not t.is_error) or (how in CHANGES and ok):
            # a later change undoes what an earlier commit or check vouched for
            changed, committed, checks = True, False, None
            continue
        if t.kind == "shell" and isinstance(cmd, str):
            if "git commit" in cmd and ok:
                committed = True
            if _TEST.search(cmd) and changed:
                checks = "passed" if ok else "failed"
    return {"changed_code": changed, "committed": committed, "checks": checks}


def episode_examples(trace: Trace, scaffold: str | None = None, skipped: list[dict[str, Any]] | None = None
                     ) -> list[Example]:
    """One row per request, standalone: the system prompt, that request's prompt and the agent's work on it,
    ending with its reply. No earlier request rides along (they cost tokens and train nothing); a follow-up
    that leans on the earlier chat (``is_followup``) is left out instead. ``meta.kind`` is ``episode``, with the
    request's own outcome (``work_outcome`` over the trace's pushback and interrupt), its tool-call count, and
    its tier: ``verified`` (checks passed after the last edit, or committed) or ``unverified``. Which episodes
    are kept is the data recipe's job (``recipe.min_calls``, ``ended_well``, ``edits_only``, ``tiers``...).
    ``skipped`` gets each request left out here, with why."""
    from opentrain.data.traces.signals import outcomes
    from opentrain.recipes.scaffolds import get

    sc = get(scaffold) if scaffold else get()
    in_repo = work_root(trace)
    root = in_repo or trace.cwd
    info = request_info(trace)
    ends = outcomes(trace)
    rows: list[Example] = []

    def skip(i: int, why: str) -> None:
        if skipped is not None:
            skipped.append({"trace": trace.trace_id, "agent": trace.agent, "request": i, "reason": why})

    for i, (prompt, steps) in enumerate(requests(trace)):
        prompt = clean_prompt(prompt)
        if not prompt:
            skip(i, "no prompt")
            continue
        if is_followup(prompt):
            skip(i, "a follow-up that leans on the earlier chat")
            continue
        try:
            part, tools, carried = _render_request(trace, i, prompt, steps, root, sc)
        except Skip as exc:
            skip(i, str(exc))
            continue
        calls = sum(len(m.get("tool_calls") or []) for m in part)
        if not calls:
            skip(i, "no tool use")
            continue
        if part[-1]["role"] != "assistant" or part[-1].get("tool_calls"):
            skip(i, "ends without a reply")
            continue
        o = ends[i] if i < len(ends) else {}
        outcome = {**o, **work_outcome(carried)}
        outcome["ended_well"] = bool(outcome["changed_code"] and not outcome.get("pushback")
                                     and not outcome.get("interrupted") and outcome["checks"] != "failed")
        tier = "verified" if outcome["checks"] == "passed" or outcome["committed"] else "unverified"
        at = info[i].get("at", "") if i < len(info) else ""
        msgs = [{"role": "system", "content": sc.system()}, *part]
        shell = {h: sum(1 for _, x in carried if x == h) for h in ("bash", "read", "write", "patch", "edit", "script")}
        rows.append({"messages": msgs, "tools": sc.tools, "scaffold": sc.name, "meta": {
            "kind": "episode", "trace": trace.trace_id, "request": i, "key": f"{trace.trace_id}:{i}",
            "agent": trace.agent, "repo": root or "", "in_repo": bool(in_repo),
            "at": trace.started_at.isoformat() if trace.started_at else "", "request_at": at,
            "outcome": outcome, "calls": calls, "edits": outcome["changed_code"], "tier": tier,
            "shell": {k: v for k, v in shell.items() if v},
            "requests": [{"request": i, "key": f"{trace.trace_id}:{i}", "start": 1, "end": len(msgs), "at": at,
                          "edits": outcome["changed_code"], "tag": request_tag(prompt, steps),
                          "subagents": len({s.agent_id for s in steps if s.agent_id}), "outcome": outcome}]}})
    return rows
