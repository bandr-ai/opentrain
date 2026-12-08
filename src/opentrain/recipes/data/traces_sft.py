"""Any agent's trace as training examples for the trained model's own tools (recipe ``data/traces``).

The trained model works through the direct runtime's five tools (``bash``, ``read_file``,
``write_file``, ``edit_file``, ``finish``), so a trace from Claude Code, Codex or any other agent is
translated into them: a shell call stays a shell call, Read/Edit/Write map one to one, a search
becomes the ``rg`` command that finds the same thing, and an apply_patch becomes the edits it makes.
A step that cannot be expressed in those tools (a web search, a subagent, an MCP tool) cannot be
learned from, so the request it belongs to is left out, with the reason, rather than trained with a
hole in it.

One example per request: the person's prompt, then the agent's work until the next prompt, ended
with ``finish``. Paths become relative to the repository, outputs are clipped as the runtime clips
them, and timing is dropped, so the example is what the model will see when it is served.
"""

from __future__ import annotations

import os
import re
import shlex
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


def translate(t: ToolUse, cwd: str | None) -> list[tuple[str, dict[str, Any], str]]:
    """(tool, arguments, result) for the runtime, for one tool use of any agent."""
    out = _home(clip(t.output or ""))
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
    raise Skip(f"uses {t.name} ({t.kind}), which the trained model will not have")


def requests(trace: Trace) -> list[tuple[str, list[Step]]]:
    """Each prompt the person typed, with the agent's main-loop steps until the next one."""
    out: list[tuple[str, list[Step]]] = []
    from opentrain.data.traces.signals import INTERRUPTED

    for s in trace.steps:
        if s.source == "user" and s.text.strip():
            if INTERRUPTED.search(s.text.strip()):
                continue  # "[Request interrupted by user]" ends a request; it is not one
            out.append((s.text.strip(), []))
        elif s.source == "agent" and not s.sidechain and out:
            out[-1][1].append(s)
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
    for s in steps:
        if not s.tools:
            if s.text.strip():
                last_text = s.text.strip()
            continue
        calls, results = [], []
        for t in s.tools:
            if BOOKKEEPING.match(t.name):
                continue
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
        msgs.append({"role": "assistant", "content": _home(s.text.strip()), "tool_calls": calls})
        msgs.extend(results)
    if n == 0:
        raise Skip("a reply with no tool use (a question or a chat)")
    summary = _home((last_text.splitlines() or ["done"])[0][:200])
    msgs.append(sc.finish(summary if sc.name != "pi" else _home(last_text[:2000]) or "Done.", n + 1))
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

    root = work_root(trace) or trace.cwd
    ends = outcomes(trace)
    reqs = requests(trace)
    info = request_info(trace)
    for i, (prompt, steps) in enumerate(reqs):
        where = {"trace": trace.trace_id, "agent": trace.agent, "request": str(i)}
        at = info[i] if i < len(info) else {}
        common = {"cwd": root or "", "at": trace.started_at.isoformat() if trace.started_at else "",
                  "request_at": at.get("at") or "", "next_prompt": at.get("next") or ""}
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
    from opentrain.recipes.scaffolds import get

    sc = get(scaffold) if scaffold else get()
    root = work_root(trace) or trace.cwd
    info = request_info(trace)
    rows: list[Example] = []
    messages: list[dict[str, Any]] = []
    spans: list[dict[str, Any]] = []

    def flush() -> None:
        nonlocal messages, spans
        if any(m.get("role") == "assistant" for m in messages):
            rows.append({"messages": [{"role": "system", "content": sc.system()}, *messages],
                         "tools": sc.tools, "scaffold": sc.name,
                         "meta": {"kind": "session", "trace": trace.trace_id, "agent": trace.agent,
                                  "repo": root or "", "edits": any(r["edits"] for r in spans),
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
            for step in steps:
                text = step.text.strip()
                # Cursor may log a vendor's reasoning summary as an ordinary message.
                if trace.agent == "cursor" and re.match(r"^\*\*[^*]+\*\*\s+I['’]m (?:focused|thinking)", text):
                    text = ""
                if text:
                    pending.append(_home(text))
                calls, results = [], []
                for tool in step.tools:
                    if BOOKKEEPING.match(tool.name):
                        continue
                    for name, args, result in translate(tool, root):
                        kind, cargs, output, code = _canonical(name, args, result)
                        name, args = sc.call(kind, cargs)
                        cid = f"request_{i}_call_{len(part)}_{len(calls)}"
                        calls.append({"id": cid, "type": "function", "function": {
                            "name": name, "arguments": sc.arguments(args)}})
                        results.append({"role": "tool", "tool_call_id": cid,
                                        "content": sc.result(kind, args, output, code)})
                if calls:
                    part.append({"role": "assistant", "content": "\n\n".join(pending), "tool_calls": calls})
                    part.extend(results)
                    pending = []
            if pending:
                part.append({"role": "assistant", "content": "\n\n".join(pending)})
        except Skip:
            flush()
            continue
        tools = [t for step in steps for t in step.tools if not BOOKKEEPING.match(t.name)]
        empty = bool(tools) and all(not (t.output or "").strip() or (t.output or "").strip() == "(no output)"
                                    for t in tools)
        if empty:
            for m in part:
                if m["role"] == "assistant":
                    m["train"] = False
        start = len(messages) + 1
        messages.extend(part)
        spans.append({"request": i, "key": f"{trace.trace_id}:{i}", "start": start,
                      "end": len(messages) + 1, "at": info[i].get("at", "") if i < len(info) else "",
                      "edits": any(changes_files(t) for t in tools), "tag": request_tag(prompt, steps)})
    flush()
    return rows
