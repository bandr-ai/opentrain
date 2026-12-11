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
_SCRATCH = [(re.compile(r"/(?:private/)?tmp/claude-\d+/[^/\s'\"]+/[^/\s'\"]+/(?:scratchpad/?)?"), "/tmp/"),
            (re.compile(r"/(?:private/)?tmp/claude-\d+/[^/\s'\"]+/?"), "/tmp/"),
            (re.compile(r"/private/tmp/"), "/tmp/"),
            (re.compile(r"/(?:private/)?var/folders/[^/\s'\"]+/[^/\s'\"]+/T/"), "/tmp/")]


def _scratch(text: str) -> str:
    for pattern, to in _SCRATCH:
        text = pattern.sub(to, text)
    return text


def _home(text: str) -> str:
    """The home folder written as ``~`` (``/Users/me/x`` -> ``~/x``, ``/Users/me`` -> ``~``)."""
    text = _scratch(text)  # an agent's scratch folder names the machine and its user: plain /tmp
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


# ---------------------------------------------------------------- python scripts that replace text, as edits
#
# Agents without a good edit tool (and Claude Code, often) change a file with a python heredoc that reads it,
# replaces exact text and writes it back. That is exactly an edit: the file, the old text, the new text. When a
# script does nothing else (literal strings only, the file it read is the file it writes) it becomes those edit
# calls, so the model learns the edit tool instead of the script. A command after the script (`&& pytest -q`)
# stays a bash call of its own. Anything the script computes (a loop, a regex, an f-string) keeps it a script.

_PY_HEREDOC = re.compile(
    r"^(?:cd\s+(\"[^\"]+\"|'[^']+'|[^\s;&|]+)\s*(?:&&|;)\s*)?"
    r"(?:uv\s+run\s+)?(?:[\w.~/-]*/)?python(?:3(?:\.\d+)?)?(?:\s+-[IuBE]+)*\s+-\s*<<-?\s*(['\"]?)(\w+)\2"
    r"[ \t]*(?:&&[ \t]*([^\n|>]*\S))?[ \t]*\n(.*?)\n\3[ \t]*(?:\n|$)(.*)$", re.DOTALL)
_REST = re.compile(r"^\s*(?:&&|;)?\s*(.*\S)\s*$", re.DOTALL)


class _NotLiteral(Exception):
    pass


def _py_replacements(src: str) -> list[tuple[str, str, str]] | None:
    """(file, old, new) for each replacement a script makes, in order, when it only reads named files, replaces
    literal text in them and writes them back; else None."""
    import ast

    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    strs: dict[str, str] = {}      # a name bound to a literal string
    paths: dict[str, str] = {}     # a name bound to a file's path (a string or a Path)
    texts: dict[str, str] = {}     # a name holding a file's text -> that file
    helpers: dict[str, str] = {}   # rep(old, new): a function replacing in a global text -> that text's name
    edits: list[tuple[str, str, str]] = []
    written: set[str] = set()

    def lit(n: Any) -> str:
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            return n.value
        if isinstance(n, ast.Name) and n.id in strs:
            return strs[n.id]
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add):
            return lit(n.left) + lit(n.right)
        raise _NotLiteral

    def path_of(n: Any) -> str:
        if isinstance(n, ast.Name) and n.id in paths:
            return paths[n.id]
        if isinstance(n, ast.Call) and _fname(n) == "Path" and len(n.args) == 1 and not n.keywords:
            return lit(n.args[0])
        return lit(n)

    def read_of(n: Any) -> str | None:  # p.read_text() / open(p).read() / Path("f").read_text()
        if not (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and not n.args):
            return None
        o = n.func.value
        if n.func.attr == "read_text":
            return path_of(o)
        if n.func.attr == "read" and isinstance(o, ast.Call) and _fname(o) == "open" and o.args:
            if len(o.args) > 1 and lit(o.args[1]) not in ("r", "rt"):
                raise _NotLiteral
            return path_of(o.args[0])
        return None

    def replaced(n: Any) -> str | None:  # t.replace(a, b) chains on a text: record each, return the text's file
        if isinstance(n, ast.Name) and n.id in texts:
            return texts[n.id]
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "replace":
            f = replaced(n.func.value)
            if f is None or len(n.args) not in (2, 3) or n.keywords:
                raise _NotLiteral
            if len(n.args) == 3 and not (isinstance(n.args[2], ast.Constant) and n.args[2].value == 1):
                raise _NotLiteral
            edits.append((f, lit(n.args[0]), lit(n.args[1])))
            return f
        return None

    def write(n: Any) -> bool:  # p.write_text(t) / open(p, "w").write(t)
        if not (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and len(n.args) == 1):
            return False
        o, arg = n.func.value, n.args[0]
        if n.func.attr == "write_text":
            target = path_of(o)
        elif n.func.attr == "write" and isinstance(o, ast.Call) and _fname(o) == "open" and len(o.args) == 2:
            if lit(o.args[1]) != "w":
                raise _NotLiteral
            target = path_of(o.args[0])
        else:
            return False
        if replaced(arg) != target:
            raise _NotLiteral
        written.add(target)
        return True

    try:
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom, ast.Assert, ast.Pass)):
                continue
            if isinstance(node, ast.FunctionDef):
                g = [x for st in node.body if isinstance(st, ast.Global) for x in st.names]
                args = [a.arg for a in node.args.args]
                body = [st for st in node.body if not isinstance(st, (ast.Global, ast.Assert, ast.Expr))
                        or (isinstance(st, ast.Expr) and not isinstance(st.value, ast.Constant))]
                if len(g) != 1 or len(args) < 2 or len(body) != 1 or not isinstance(body[0], ast.Assign):
                    return None
                v = body[0].value  # s = s.replace(a, b[, n])
                if not (isinstance(v, ast.Call) and isinstance(v.func, ast.Attribute) and v.func.attr == "replace"
                        and isinstance(v.func.value, ast.Name) and v.func.value.id == g[0]
                        and [getattr(x, "id", None) for x in v.args[:2]] == args[:2]):
                    return None
                helpers[node.name] = g[0]
                continue
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                name, v = node.targets[0].id, node.value
                f = read_of(v)
                if f is not None:
                    texts[name] = f
                    continue
                if isinstance(v, ast.Call) and _fname(v) == "Path":
                    paths[name] = path_of(v)
                    continue
                f = replaced(v) if not (isinstance(v, ast.Name) and v.id not in texts) else None
                if f is not None:
                    texts[name] = f
                    continue
                val = lit(v)
                strs[name] = val
                if re.fullmatch(r"[\w.~/@+-]+\.\w{1,6}", val):
                    paths[name] = val
                continue
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                c = node.value
                if _fname(c) == "print":
                    continue
                if _fname(c) in helpers and isinstance(c.func, ast.Name):
                    t = helpers[c.func.id]
                    if t not in texts or len(c.args) < 2:
                        return None
                    edits.append((texts[t], lit(c.args[0]), lit(c.args[1])))
                    continue
                if write(c):
                    continue
                return None
            if isinstance(node, ast.With) and len(node.items) == 1 and len(node.body) == 1:
                it, st = node.items[0], node.body[0]
                ctx = it.context_expr
                if (isinstance(ctx, ast.Call) and _fname(ctx) == "open" and len(ctx.args) == 2
                        and lit(ctx.args[1]) == "w" and isinstance(it.optional_vars, ast.Name)
                        and isinstance(st, ast.Expr) and isinstance(st.value, ast.Call)
                        and isinstance(st.value.func, ast.Attribute) and st.value.func.attr == "write"
                        and getattr(st.value.func.value, "id", None) == it.optional_vars.id
                        and len(st.value.args) == 1):
                    target = path_of(ctx.args[0])
                    if replaced(st.value.args[0]) != target:
                        return None
                    written.add(target)
                    continue
            return None
    except _NotLiteral:
        return None
    edits = [(f, a, b) for f, a, b in edits if f in written and a and a != b]
    if not edits or {f for f, _, _ in edits} != written:
        return None
    return edits


def _fname(c: Any) -> str | None:
    f = getattr(c, "func", None)
    return getattr(f, "id", None) or getattr(f, "attr", None)


def py_replace(cmd: str) -> tuple[str | None, list[tuple[str, str, str]], str] | None:
    """A python heredoc that only replaces literal text in named files: (the folder it ran in, the
    (file, old, new) replacements, the command after it or ""), else None."""
    m = _PY_HEREDOC.match(cmd.strip())
    if not m:
        return None
    base, chained, body, after = m.group(1), m.group(4), m.group(5), m.group(6)
    rest = [chained] if chained else []  # `python3 - <<'EOF' && pytest -q` runs pytest after the script
    if after.strip():
        r = _REST.match(after)
        if not r or r.group(1).startswith(("|", ">")):
            return None  # its output piped or redirected: the script is part of a bigger command
        rest.append(r.group(1))
    rest = " && ".join(rest) if len(rest) < 2 else None
    if rest is None:
        return None
    if not m.group(2) and re.search(r"[$`\\]", body):
        return None  # an unquoted heredoc: the shell expanded this text before python saw it
    edits = _py_replacements(body)
    if not edits:
        return None
    return (base.strip("\"'") if base else None), edits, rest or ""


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
        if how in ("edit", "script") and code == 0 and not t.is_error:
            conv = _replace_calls(cmd, t, cwd, out, code)
            if conv:
                return conv, "patch"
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


def _replace_calls(cmd: str, t: ToolUse, cwd: str | None, out: str, code: int) -> list[tuple[str, dict[str, Any], str]]:
    """A text-replacing python script (``py_replace``) as edit calls on files inside the repository, then the
    command that ran after it as bash with the call's output; [] when it cannot be carried that way."""
    r = py_replace(cmd)
    if r is None:
        return []
    base, edits, rest = r
    calls: list[tuple[str, dict[str, Any], str]] = []
    for f, old, new in edits:
        path = _shell_path(f, base, t, cwd)
        if not path:
            return []  # a scratch file or one outside the repository: not this repository's code
        calls.append(("edit_file", {"path": path, "old_string": old, "new_string": new}, "edited"))
    if rest:
        lead = f"cd {shlex.quote(base)} && " if base else ""
        calls.append(("bash", {"command": relative_command(lead + rest, cwd)}, f"exit code {code}\n{out}"))
    return calls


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
                    ) -> tuple[list[dict[str, Any]], list[ToolUse], list[tuple[ToolUse, str]], dict[int, str]]:
    """One request as the scaffold's messages (the user's prompt, then the agent's turns and results), the
    tool uses it kept, how each was carried (``translate_call``), and what each reply with calls did, by its
    index in the messages (``_mark``). ``Skip`` when it cannot be expressed.
    A reply with a failed action, an untranslatable shell edit or an inline script is context only; so is
    every reply when no call recorded any output, and a reply that reaches outside the repository."""
    part = [sc.user(_home(prompt))]
    pending: list[str] = []
    carried: list[tuple[ToolUse, str]] = []
    marks: dict[int, str] = {}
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
        did: list[str] = []
        for tool in step.tools:
            if BOOKKEEPING.match(tool.name) or id(tool) in cut:
                continue
            failed = failed or failed_action(tool)
            translated, how = translate_call(tool, root)
            carried.append((tool, how))
            did.append(_mark(tool, how))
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
            marks[len(part)] = ("failed" if "failed" in did else "work" if "work" in did
                                else "aside" if all(d == "aside" for d in did) else "other")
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
    return part, tools, carried, marks


_ASIDE = re.compile(r"^\s*(?:cd\s+\S+\s*&&\s*)?(?:git\s+(?:status|diff|log|show|add|commit|push|branch|rev-parse|"
                    r"remote|fetch)|gh\s+pr\s+(?:create|view)|ls|pwd|cat|head|tail|wc|rg|grep|find|tree|echo|which|"
                    r"nl|sed\s+-n)\b")


def _mark(t: ToolUse, how: str) -> str:
    """What one call did, for where a request's work ends: ``work`` (a change that went through, or a check
    after which tests, a linter or a type checker passed), ``failed`` (a change or a check that failed),
    ``aside`` (reading around or committing: a read, a search, ``git status/diff/commit``...) or ``other``."""
    from opentrain.data.traces import EDIT_KINDS
    from opentrain.data.traces.signals import _TEST

    cmd = t.args.get("command")
    cmd = " ".join(map(str, cmd)) if isinstance(cmd, list) else str(cmd or "")
    ok = not (t.is_error or t.exit_code not in (None, 0)) and not failed_action(t)
    if t.kind in EDIT_KINDS or how in CHANGES:
        return "work" if ok else "failed"
    if t.kind == "shell" and _TEST.search(cmd):
        return "work" if ok else "failed"
    if t.kind in ("read", "search") or how == "read" or (t.kind == "shell" and how == "bash" and _ASIDE.match(cmd)):
        return "aside"
    return "other"


def end_at_work(part: list[dict[str, Any]], marks: dict[int, str]) -> tuple[list[dict[str, Any]], int]:
    """A request's messages without the calls after its last work (``_mark``: the last change that went through
    or passing check) when they only read around or commit, keeping the closing reply: the model learns to stop
    when the work is done and say so, not to wander. The calls are kept when any of them is other work (a
    failed check, running the program...), and so is a request with no work or no closing reply. Also how many
    calls were cut."""
    work = [j for j, m in marks.items() if m == "work"]
    if not work or not part or part[-1].get("role") != "assistant" or part[-1].get("tool_calls"):
        return part, 0
    j = max(work) + 1
    while j < len(part) and part[j].get("role") == "tool":
        j += 1
    tail = part[j:-1]
    if not tail or any(marks.get(k) != "aside" for k in range(j, len(part) - 1) if part[k].get("role") == "assistant"):
        return part, 0
    return [*part[:j], part[-1]], sum(len(m.get("tool_calls") or []) for m in tail)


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
            part, tools, _, _ = _render_request(trace, i, prompt, steps, root, sc)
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


# ---------------------------------------------------------------- one request as one training example
#
# The model is evaluated on one instruction, worked alone to an edit and a passing check, then finished. A
# whole chat session (questions, status checks, explanations to the person, "now?") does not look like that,
# and trained on it the model learned to stop early and talk (the Dec 10 rehearsal: base edited files in 86%
# of sealed attempts, the session-trained model in 22%). So the person's traces train one request at a time,
# only requests that changed code and were seen to work, each cut to end at its last verified work.

EDIT_TOOLS = {"edit", "write", "edit_file", "write_file"}

_REPLY = re.compile(
    r"^\W*(?:yes|yeah|yep|yup|no|nope|ok|okay|k|sure|so|and|but|also|then|now|again|wait|continue|go on|go ahead|"
    r"do (?:it|that|this|those|them|both)|let'?s do|lets do|same|both|that|this|it|those|these|them|how'?s|hows|"
    r"what about|alright|cool|great|perfect|nice|thanks|thx|good|fine|right)\b|^\W*\d[.)]\s", re.IGNORECASE)
_REFERS = re.compile(
    r"\b(?:as (?:i|you|we) (?:said|discussed|mentioned)|like (?:u|you) said|you (?:said|suggested|mentioned)|"
    r"as discussed|(?:same )?as before|the above|what you (?:said|found|suggested)|"
    r"(?:your|that|this) (?:plan|suggestion|recommendation|idea|approach|option|list)|options? (?:\d+|[a-d]))\b"
    r"|\[Assistant quote\]", re.IGNORECASE)
FOLLOW_UP_WORDS = 12
"""A later request in a session shorter than this ("run it", "now fix the other one too") leans on the chat
before it: on its own it is not something a model could act on."""


def leans_on_chat(prompt: str, first: bool) -> bool:
    """Whether a request only makes sense after the chat before it: it points back ("as you said", "your
    plan", "option 2"), or it is a later request of its session that answers the agent ("yes", "no so...",
    "ok now...", "do it", "2. ...") or is too short to stand alone (under ``FOLLOW_UP_WORDS`` words). A keyword check:
    it drops some requests that would have stood alone, which is the safe side."""
    text = " ".join(clean_prompt(prompt).split())
    words = len(text.split())
    if words < 3 or _REFERS.search(text):
        return True
    return not first and (words < FOLLOW_UP_WORDS or bool(_REPLY.match(text)))


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") for p in content or [] if isinstance(p, dict))


def _passed(result: str) -> bool:
    """Whether a shell result (either scaffold's format) says the command exited 0."""
    m = re.match(r"exit code (-?\d+)\n", result)
    if m:
        return m.group(1) == "0"
    return not re.search(r"Command exited with code -?\d+\s*$", result)


def _command(fn: dict[str, Any]) -> str:
    try:
        args = json.loads(fn.get("arguments") or "{}")
    except ValueError:
        return ""
    return str(args.get("command") or "") if isinstance(args, dict) else ""


def is_edit(fn: dict[str, Any]) -> bool:
    """Whether a tool call (``{"name", "arguments"}``) changes a file in the repository: an edit or write tool, or
    a shell command that writes files (``sed -i``, a heredoc into python, ``cat >``: ``traces.SHELL_EDIT``) and
    does not reach outside the repository (a log written to /tmp is not a code change)."""
    from opentrain.data.traces import SHELL_EDIT

    if fn.get("name") in EDIT_TOOLS:
        return True
    cmd = _command(fn) if fn.get("name") == "bash" else ""
    return bool(cmd) and bool(SHELL_EDIT.search(cmd)) and not OUTSIDE.search(cmd) and not _TMP.search(cmd)


_TMP = re.compile(r"(?<![\w.~-])/tmp/")
"""A scratch file (``relative_command`` turns an agent's own scratchpad into /tmp): not a code change, though /tmp
is no longer "outside" for masking."""
_TOOL_ERROR = re.compile(r"^\s*(?:error\b|failed\b|could not\b|cannot\b|no such file|not found\b)|<tool_use_error>",
                         re.IGNORECASE)


def _edit_worked(m: dict[str, Any], fn: dict[str, Any], result: str) -> bool:
    """Whether an edit call did change the file: a shell edit exited 0; an edit or write tool's result is not an
    error, and its reply was not made context only for a failed action (``failed_action``: the scaffold's result
    text may not say it failed)."""
    if fn.get("name") == "bash":
        return _passed(result)
    return not _TOOL_ERROR.search(result or "") and m.get("train", True) is not False


def last_work(messages: list[dict[str, Any]]) -> int | None:
    """The index of the last assistant message that edits a file (and the edit worked: a failed edit is not
    work) or runs a check (tests, a linter, a type checker) that passes: where the request's own work ends."""
    from opentrain.data.traces.signals import _TEST

    results = {m.get("tool_call_id"): _text(m.get("content")) for m in messages if m.get("role") == "tool"}
    last = None
    for i, m in enumerate(messages):
        if m.get("role") != "assistant":
            continue
        for c in m.get("tool_calls") or []:
            fn = c.get("function") or {}
            result = results.get(c.get("id"), "")
            if (is_edit(fn) and _edit_worked(m, fn, result)) or (
                    fn.get("name") == "bash" and _TEST.search(_command(fn)) and _passed(result)):
                last = i
    return last


def cut_to_work(ex: Example) -> Example:
    """The example ending at its last edit or passing check (with its results), then the scaffold's finish
    ("Done."). What came after (the explanation to the person, a commit, reading around) is cut, so the model
    learns to finish when the work is done, not to write a report. ``Skip`` when there is no such step."""
    from opentrain.recipes.scaffolds import get

    msgs = ex["messages"]
    i = last_work(msgs)
    if i is None:
        raise Skip("no edit or passing check to end on")
    j = i + 1
    while j < len(msgs) and msgs[j].get("role") == "tool":
        j += 1
    sc = get(ex.get("scaffold") or "pi")
    calls = sum(len(m.get("tool_calls") or []) for m in msgs[:j])
    out = {k: v for k, v in ex.items() if k != "invented_ending"}  # the finish is ours on purpose, not a gap
    out["messages"] = [*msgs[:j], sc.finish("Done.", calls + 1)]
    return out


def verified(outcome: dict[str, Any] | None) -> bool:
    """A request whose work was checked: its checks passed after the last edit, or it was committed."""
    return bool(outcome) and (outcome.get("checks") == "passed" or bool(outcome.get("committed")))


def trains_edit(ex: Example) -> bool:
    """Whether a reply the model is trained on (not context only) makes an edit or write call. A shell edit
    (``sed -i``, a script) stays context only, so a row whose only changes were made that way teaches reading
    and running things, then stopping: the model never learns the edit."""
    return any(m.get("role") == "assistant" and m.get("train", True) is not False
               and any((c.get("function") or {}).get("name") in EDIT_TOOLS for c in m.get("tool_calls") or [])
               for m in ex.get("messages") or [])


SHELL_CHANGE_KINDS = frozenset({"write", "edit", "patch", "script"})
"""``shell_kind`` results that change files or run an inline script: the habit the trained model must not learn."""


def teacher_pass(ex: Example) -> Example | None:
    """A teacher's pass as the model should learn it. A reply whose bash call changes files (``sed -i``, a
    ``python - <<EOF`` that rewrites a file, ``cat > f``, apply_patch) or runs an inline script stays in as
    context only, like the same call in the person's own sessions; reads, searches and test runs are trained.
    None when no edit or write call is left to train on: a pass made wholly through the shell would teach
    reading and running things, then stopping."""
    for m in ex.get("messages") or []:
        if m.get("role") != "assistant" or m.get("train", True) is False:
            continue
        for c in m.get("tool_calls") or []:
            fn = c.get("function") or {}
            if fn.get("name") == "bash" and shell_kind(_command(fn))[0] in SHELL_CHANGE_KINDS:
                m["train"] = False
                break
    return ex if trains_edit(ex) else None


def edited(ex: Example) -> bool:
    """Whether a request example changed code in a way it trains: ``meta.edits`` when its builder recorded it
    (``episode_examples``: each shell write placed inside or outside the repository, failed ones not counted)
    and a trained reply makes that edit (``trains_edit``), else any call that ``is_edit`` (a follow-up's from its
    own prompt on: its context is not its work)."""
    meta = ex.get("meta") or {}
    if meta.get("kind") in ("request", "episode") and isinstance(meta.get("edits"), bool):
        return meta["edits"] and trains_edit(ex)
    msgs = ex.get("messages") or []
    if meta.get("follows"):
        msgs = msgs[max(i for i, m in enumerate(msgs) if m.get("role") == "user"):]
    return any(is_edit(c.get("function") or {}) for m in msgs for c in m.get("tool_calls") or [])


LEANS = "leans on earlier chat (a follow-up that makes no sense alone)"
CONTEXT_REQUESTS = 3
"""Most earlier requests of its session a follow-up gets as context."""
CONTEXT_MAX_TOKENS = 4000
"""Most tokens (about 4 characters each) of earlier requests a follow-up gets as context; a nearer request that
does not fit leaves the older ones out, and when even the one just before does not fit, the follow-up goes."""
MAX_TURNS = 60
"""A request with more model turns than this is left out, not windowed: long ones teach wandering."""
_THINKING = re.compile(r"<(think|thinking|reasoning)>.*?</\1>\s*", re.DOTALL)


def left_out(ex: Example, follow_ups: bool = False) -> str | None:
    """Why one request example is not trained on, or None. Kept: it changed code; its checks passed, it was
    committed or it ended well (``traces.signals.outcomes``); the person did not stop it or push back; and it
    stands alone (``leans_on_chat``). With ``follow_ups``, a follow-up is not left out here: ``request_rows``
    gives it the requests it follows as context."""
    meta = ex.get("meta") or {}
    o = meta.get("outcome")
    if not o:
        return "no outcome recorded (import the traces again)"
    edits = edited(ex)
    if not o.get("changed_code", edits) or not edits:
        return "changed no code"
    if o.get("interrupted") or o.get("pushback"):
        return "stopped or pushed back by the person"
    if not (verified(o) or o.get("ended_well")):
        return "no passing check, commit or good ending"
    if not follow_ups and not meta.get("follows") and follows(ex):
        return LEANS
    return None


def follows(ex: Example) -> bool:
    """Whether a request example is a follow-up (``leans_on_chat``); one that already carries the requests it
    follows as context (``meta.follows``) is."""
    meta = ex.get("meta") or {}
    if meta.get("follows"):
        return True
    user = next((_text(m.get("content")) for m in ex.get("messages") or [] if m.get("role") == "user"), "")
    return leans_on_chat(user, str(meta.get("request", "0")) == "0")


def session_requests(sessions: list[Example]) -> dict[str, list[dict[str, Any]]]:
    """Each request of the imported sessions (``traces/sessions.jsonl``), by ``trace:request``: its messages
    (the prompt, then the agent's work, already in the trained model's format)."""
    out: dict[str, list[dict[str, Any]]] = {}
    for row in sessions:
        meta = row.get("meta") or {}
        msgs = row.get("messages") or []
        for span in meta.get("requests") or []:
            out[f"{meta.get('trace')}:{span.get('request')}"] = msgs[span.get("start", 0):span.get("end", 0)]
    return out


def _approx_tokens(value: Any) -> int:
    return len(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)) // 4


def _short(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """An earlier request as context only (``train: false``): its prompt, the edits it made (calls and results),
    and its last reply to the person. Reading around and tests are left out."""
    user = next((dict(m) for m in msgs if m.get("role") == "user"), None)
    if user is None:
        return []
    calls = [c for m in msgs if m.get("role") == "assistant" for c in m.get("tool_calls") or []
             if is_edit(c.get("function") or {})]
    ids = {c.get("id") for c in calls}
    reply = next((_THINKING.sub("", _text(m.get("content"))).strip() for m in reversed(msgs)
                  if m.get("role") == "assistant" and _text(m.get("content")).strip()), "")
    out = [user]
    if calls:
        out.append({"role": "assistant", "content": "", "tool_calls": calls, "train": False})
        out += [{**m, "train": False} for m in msgs if m.get("role") == "tool" and m.get("tool_call_id") in ids]
    out.append({"role": "assistant", "content": reply or "Done.", "train": False})
    return out


def with_context(ex: Example, requests_by_key: dict[str, list[dict[str, Any]]]) -> Example:
    """A follow-up with the requests of its session it follows put before it as context, nothing of them
    trained (``_short``): up to ``CONTEXT_REQUESTS`` of them, nearest first, within ``CONTEXT_MAX_TOKENS``.
    ``Skip`` when the request just before it is missing (it could not be translated) or too long."""
    meta = ex.get("meta") or {}
    trace, i = meta.get("trace"), int(meta.get("request") or 0)
    context: list[dict[str, Any]] = []
    used, follows_on = 0, []
    for j in range(i - 1, max(-1, i - 1 - CONTEXT_REQUESTS), -1):
        msgs = requests_by_key.get(f"{trace}:{j}")
        part = _short(msgs) if msgs else []
        n = _approx_tokens(part)
        if not part or used + n > CONTEXT_MAX_TOKENS:
            if not context:
                raise Skip("a follow-up whose earlier request was left out of its session (a tool the model "
                           "lacks)" if not part else f"a follow-up whose earlier request is over "
                           f"{CONTEXT_MAX_TOKENS} tokens of context")
            break
        context, used = part + context, used + n
        follows_on.insert(0, j)
    if not context:
        raise Skip(LEANS)  # the first request of its session: nothing to show
    msgs = ex["messages"]
    return {**ex, "messages": [msgs[0], *context, *msgs[1:]], "meta": {**meta, "follows": follows_on}}


def student_format(ex: Example) -> Example:
    """The example exactly as the student is served and scored (pi, thinking off): the scaffold's current
    system prompt and tools (rows imported before pi's capture changed get the new ones), no reasoning text,
    and every tool output clipped as the runtime clips it (``clip``)."""
    from opentrain.evals.runtime.direct import MAX_OUTPUT
    from opentrain.recipes.scaffolds import get

    sc = get(ex.get("scaffold") or "pi")
    msgs = []
    for m in ex.get("messages") or []:
        if m.get("role") == "system":
            m = {"role": "system", "content": sc.system()}
        elif m.get("role") == "assistant":
            m = {k: v for k, v in m.items() if k not in ("reasoning_content", "reasoning", "thinking")}
            if isinstance(m.get("content"), str):
                m["content"] = _THINKING.sub("", m["content"])
        elif m.get("role") == "tool" and isinstance(m.get("content"), str) and len(m["content"]) > MAX_OUTPUT + 200:
            m = {**m, "content": clip(m["content"])}
        msgs.append(m)
    return {**ex, "messages": msgs, "tools": sc.tools, "scaffold": sc.name}


def edited_paths(ex: Example) -> frozenset[str]:
    """The files a request's trained turns edit or write (its own work, not its context's)."""
    out = set()
    for m in ex.get("messages") or []:
        if m.get("role") != "assistant" or m.get("train", True) is False:
            continue
        for c in m.get("tool_calls") or []:
            fn = c.get("function") or {}
            if fn.get("name") in EDIT_TOOLS | {"edit", "write"}:
                try:
                    path = json.loads(fn.get("arguments") or "{}").get("path")
                except (ValueError, AttributeError):
                    path = None
                if path:
                    out.add(str(path).removeprefix("./"))
    return frozenset(out)


def _instruction(ex: Example) -> str:
    """A request's prompt, normalized; a follow-up's with the prompts it follows ("continue" after one request
    is not a repeat of "continue" after another)."""
    users = [_text(m.get("content")) for m in ex.get("messages") or [] if m.get("role") == "user"]
    return "\n".join(" ".join(clean_prompt(u).lower().split()) for u in users)


def request_rows(rows: list[Example], sessions: list[Example] | None = None) -> tuple[list[Example], dict[str, int]]:
    """The person's request examples to train on, each cut to its last verified work (``cut_to_work``) and
    marked ``meta.kind = "request"`` and ``meta.verified`` (its own work only); and how many were dropped, by
    reason. With ``sessions`` (the imported sessions), a follow-up that passes the same rule comes in with the
    requests it follows as untrained context (``with_context``, ``meta.follows``). Left out too: a request longer
    than ``MAX_TURNS`` model turns or ``diagnostics.REQUEST_MAX_TOKENS``, and a repeat (same request text and same
    files edited as one kept before)."""
    from collections import Counter


    by_key = session_requests(sessions) if sessions is not None else None
    keep: list[Example] = []
    dropped: Counter = Counter()
    for ex in rows:
        why = left_out(ex, follow_ups=by_key is not None)
        try:
            if why is None and by_key is not None and follows(ex):
                ex = with_context(ex, by_key)
            if why is None:
                ex = student_format(cut_to_work(ex))
        except Skip as exc:
            why = str(exc)
        if why:
            dropped[why] += 1
            continue
        meta = ex.get("meta") or {}
        ex["meta"] = {**meta, "kind": "request", "verified": verified(meta.get("outcome"))}
        keep.append(ex)
    keep, cut = guard(keep)
    dropped.update(cut)
    return keep, dict(dropped)


def own_turns(ex: Example) -> int:
    """The model turns of a request's own work: after its prompt (a follow-up's context is not counted)."""
    msgs = ex.get("messages") or []
    last_user = max((i for i, m in enumerate(msgs) if m.get("role") == "user"), default=-1)
    return sum(m.get("role") == "assistant" for m in msgs[last_user + 1:])


def guard(rows: list[Example]) -> tuple[list[Example], dict[str, int]]:
    """The person's request rows without the ones too long to train whole (over ``MAX_TURNS`` model turns of
    its own work, or ``diagnostics.REQUEST_MAX_TOKENS`` with its context once the default recipe's
    ``clip_outputs`` has cut its tool outputs: left out, never windowed) and the repeats (the same request text,
    a follow-up's context prompts included, and the same files edited by its own work as another kept row). Of
    repeats, a verified one is kept, else the first. Rows keep their order; also how many went, by reason."""
    from collections import Counter

    from opentrain.recipes.data.diagnostics import REQUEST_MAX_TOKENS
    from opentrain.recipes.data.recipe import CLIP_OUTPUT_TOKENS, TOKEN_CHARS, clipped

    clip_chars = round(CLIP_OUTPUT_TOKENS * TOKEN_CHARS)

    def tokens(ex: Example) -> int:
        return _approx_tokens(clipped(ex["messages"], clip_chars))

    dropped: Counter = Counter()
    drop: set[int] = set()
    seen: set[tuple[str, frozenset[str]]] = set()
    for i in sorted(range(len(rows)), key=lambda i: not (rows[i].get("meta") or {}).get("verified")):
        ex = rows[i]
        why = None
        key = (_instruction(ex), edited_paths(ex))
        if own_turns(ex) > MAX_TURNS:
            why = f"longer than {MAX_TURNS} model turns"
        elif tokens(ex) > REQUEST_MAX_TOKENS:
            why = f"longer than {REQUEST_MAX_TOKENS} tokens"
        elif key in seen:
            why = "the same request and files as another kept one"
        else:
            seen.add(key)
        if why:
            dropped[why] += 1
            drop.add(i)
    return [ex for i, ex in enumerate(rows) if i not in drop], dict(dropped)


def episode_rows(rows: list[Example]) -> tuple[list[Example], dict[str, int]]:
    """The person's requests built by ``episode_examples`` to train on (``left_out``: a follow-up comes with
    its context already), each in the student's exact format (``student_format``: pi's current system prompt
    and tools, no reasoning, outputs clipped as the runtime clips them; the recipe's ``clip_outputs`` cuts them
    further), without long ones and repeats (``guard``), marked ``meta.kind = "request"`` and ``meta.verified``
    (its own work's tier); and how many were dropped, by reason."""
    from collections import Counter

    keep: list[Example] = []
    dropped: Counter = Counter()
    for ex in rows:
        why = left_out(ex)
        if why:
            dropped[why] += 1
            continue
        ex = student_format(ex)
        meta = ex["meta"]
        ex["meta"] = {**meta, "kind": "request", "verified": meta.get("tier") == "verified"}
        keep.append(ex)
    keep, cut = guard(keep)
    dropped.update(cut)
    return keep, dict(dropped)


# ---------------------------------------------------------------- episodes: one standalone request per row

def is_followup(prompt: str, first: bool = False) -> bool:
    """A prompt that only makes sense after the chat before it: ``leans_on_chat`` (one rule for every build of
    the person's requests). Such a request trains only with the requests it follows as context
    (``with_context``)."""
    return leans_on_chat(prompt, first)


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
    """One row per request: the system prompt, that request's prompt and the agent's work on it, ending with its
    reply. No earlier request rides along, except before a follow-up that leans on the earlier chat
    (``leans_on_chat``): up to ``CONTEXT_REQUESTS`` earlier requests of the session, each its prompt, its edits
    and its last reply, none trained (``with_context``, ``meta.follows``); a follow-up with nothing to show
    (the first request, or the one just before it could not be rendered or is too long) is left out. Its
    outcome and tier are its own work's only. Calls after the last work that only
    read around or commit are cut, the closing reply kept (``end_at_work``). ``meta.kind`` is ``request`` (what
    the build's diagnostics and the trainer read, like ``request_rows``), with the request's own outcome
    (``work_outcome`` over the trace's pushback and interrupt), its tool-call count, and its tier: ``verified``
    (checks passed after the last edit, or committed; also ``meta.verified``) or ``unverified``. Which episodes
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
    rendered: dict[str, list[dict[str, Any]]] = {}  # each request as rendered, for the follow-ups after it

    def skip(i: int, why: str) -> None:
        if skipped is not None:
            skipped.append({"trace": trace.trace_id, "agent": trace.agent, "request": i, "reason": why})

    for i, (prompt, steps) in enumerate(requests(trace)):
        prompt = clean_prompt(prompt)
        if not prompt:
            skip(i, "no prompt")
            continue
        follow_up = leans_on_chat(prompt, i == 0)
        if follow_up and i == 0:
            skip(i, "a follow-up that leans on the earlier chat")
            continue
        try:
            part, tools, carried, marks = _render_request(trace, i, prompt, steps, root, sc)
        except Skip as exc:
            skip(i, str(exc))
            continue
        rendered[f"{trace.trace_id}:{i}"] = part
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
        part, cut = end_at_work(part, marks)
        calls -= cut
        at = info[i].get("at", "") if i < len(info) else ""
        msgs = [{"role": "system", "content": sc.system()}, *part]
        shell = {h: sum(1 for _, x in carried if x == h) for h in ("bash", "read", "write", "patch", "edit", "script")}
        row = {"messages": msgs, "tools": sc.tools, "scaffold": sc.name, "meta": {
            "kind": "request", "trace": trace.trace_id, "request": i, "key": f"{trace.trace_id}:{i}",
            "agent": trace.agent, "repo": root or "", "in_repo": bool(in_repo),
            "at": trace.started_at.isoformat() if trace.started_at else "", "request_at": at,
            "outcome": outcome, "calls": calls, "edits": outcome["changed_code"], "tier": tier,
            "verified": tier == "verified", **({"cut_after_work": cut} if cut else {}),
            "shell": {k: v for k, v in shell.items() if v},
            "requests": [{"request": i, "key": f"{trace.trace_id}:{i}", "start": 1, "end": len(msgs), "at": at,
                          "edits": outcome["changed_code"], "tag": request_tag(prompt, steps),
                          "subagents": len({s.agent_id for s in steps if s.agent_id}), "outcome": outcome}]}}
        if follow_up:
            try:
                row = with_context(row, rendered)
            except Skip as exc:
                skip(i, str(exc))
                continue
            # the request's span covers its context: what is held back or left out reads the context too
            row["meta"]["requests"][0]["end"] = len(row["messages"])
        rows.append(row)
    return rows


REQUEST_KINDS = ("request", "episode")
"""``meta.kind`` of one standalone request per row: ``request`` (``episode_examples``, ``request_rows``), and
``episode`` on rows imported before the two builds shared a name."""
