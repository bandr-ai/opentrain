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
OUTSIDE = re.compile(r"(?<![\w.])~(?:/|(?![\w.-]))|/Users/|/home/|/private/|/var/folders|/tmp/|/opt/homebrew|"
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
    return _home(cmd)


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


def translate(t: ToolUse, cwd: str | None) -> list[tuple[str, dict[str, Any], str]]:
    """(tool, arguments, result) for the runtime, for one tool use of any agent."""
    out = _home(clip(clean_output(t.output or "")))
    if t.kind == "shell":
        cmd = t.args.get("command")
        cmd = " ".join(map(str, cmd)) if isinstance(cmd, list) else cmd
        if not isinstance(cmd, str) or not cmd.strip():
            raise Skip("a shell call with no command")
        code = t.exit_code if t.exit_code is not None else (1 if t.is_error else 0)
        return [("bash", {"command": relative_command(cmd, cwd)}, f"exit code {code}\n{out}")]
    if t.kind == "read":
        args = {"path": _rel(str(t.args.get("path") or ""), cwd)}
        for k in ("offset", "limit"):
            if isinstance(t.args.get(k), int):
                args[k] = t.args[k]
        return [("read_file", args, out)]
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
            for name, args, result in translate(t, cwd):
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


def session_examples(trace: Trace, scaffold: str | None = None) -> list[Example]:
    """Replay consecutive supported requests, without manufacturing an ending.

    Unsupported requests are hard boundaries: subsequent work must not train against a history
    with missing actions. Request offsets are exclusive and include the user's message.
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
        part = [sc.user(_home(prompt))]
        pending: list[str] = []
        try:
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
                    for name, args, result in translate(tool, root):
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
        except Skip:
            flush()
            continue
        tools = [t for step in steps for t in step.tools if not BOOKKEEPING.match(t.name) and id(t) not in cut]
        empty = bool(tools) and all(not (t.output or "").strip() or (t.output or "").strip() == "(no output)"
                                    for t in tools)
        if empty:
            for m in part:
                if m["role"] == "assistant":
                    m["train"] = False
        mask_outside(part)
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
    return bool(cmd) and bool(SHELL_EDIT.search(cmd)) and not OUTSIDE.search(cmd)


def last_work(messages: list[dict[str, Any]]) -> int | None:
    """The index of the last assistant message that edits a file or runs a check (tests, a linter, a type
    checker) that passes: where the request's own work ends."""
    from opentrain.data.traces.signals import _TEST

    results = {m.get("tool_call_id"): _text(m.get("content")) for m in messages if m.get("role") == "tool"}
    last = None
    for i, m in enumerate(messages):
        if m.get("role") != "assistant":
            continue
        for c in m.get("tool_calls") or []:
            fn = c.get("function") or {}
            if is_edit(fn) or (fn.get("name") == "bash" and _TEST.search(_command(fn))
                               and _passed(results.get(c.get("id"), ""))):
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
    edits = any(is_edit(c.get("function") or {}) for m in ex.get("messages") or [] for c in m.get("tool_calls") or [])
    if not o.get("changed_code", edits) or not edits:
        return "changed no code"
    if o.get("interrupted") or o.get("pushback"):
        return "stopped or pushed back by the person"
    if not (verified(o) or o.get("ended_well")):
        return "no passing check, commit or good ending"
    if not follow_ups and follows(ex):
        return LEANS
    return None


def follows(ex: Example) -> bool:
    """Whether a request example is a follow-up (``leans_on_chat``)."""
    meta = ex.get("meta") or {}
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
    users = [_text(m.get("content")) for m in ex.get("messages") or [] if m.get("role") == "user"]
    return " ".join(clean_prompt(users[-1]).lower().split()) if users else ""


def request_rows(rows: list[Example], sessions: list[Example] | None = None) -> tuple[list[Example], dict[str, int]]:
    """The person's request examples to train on, each cut to its last verified work (``cut_to_work``) and
    marked ``meta.kind = "request"`` and ``meta.verified`` (its own work only); and how many were dropped, by
    reason. With ``sessions`` (the imported sessions), a follow-up that passes the same rule comes in with the
    requests it follows as untrained context (``with_context``, ``meta.follows``). Left out too: a request longer
    than ``MAX_TURNS`` model turns or ``diagnostics.REQUEST_MAX_TOKENS``, and a repeat (same request text and same
    files edited as one kept before)."""
    from collections import Counter

    from opentrain.recipes.data.diagnostics import REQUEST_MAX_TOKENS

    by_key = session_requests(sessions) if sessions is not None else None
    keep: list[Example] = []
    dropped: Counter = Counter()
    seen: set[tuple[str, frozenset[str]]] = set()
    for ex in rows:
        why = left_out(ex, follow_ups=by_key is not None)
        try:
            if why is None and by_key is not None and follows(ex):
                ex = with_context(ex, by_key)
            if why is None:
                ex = student_format(cut_to_work(ex))
        except Skip as exc:
            why = str(exc)
        if why is None:
            turns = sum(m.get("role") == "assistant" for m in ex["messages"])
            key = (_instruction(ex), edited_paths(ex))
            if turns > MAX_TURNS:
                why = f"longer than {MAX_TURNS} model turns"
            elif _approx_tokens(ex["messages"]) > REQUEST_MAX_TOKENS:
                why = f"longer than {REQUEST_MAX_TOKENS} tokens"
            elif key in seen:
                why = "the same request and files as another kept one"
            else:
                seen.add(key)
        if why:
            dropped[why] += 1
            continue
        meta = ex.get("meta") or {}
        ex["meta"] = {**meta, "kind": "request", "verified": verified(meta.get("outcome"))}
        keep.append(ex)
    return keep, dict(dropped)
