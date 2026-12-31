"""The ``opentrain`` command: a handful of verbs, shaped like opencode's.

    opentrain [dir]              the web app for this folder (same as opentrain web)
    opentrain run "..."          one instruction, no interface: prints the answer, exits
    opentrain serve              the server in the foreground (for a remote or headless box)
    opentrain web [dir]          the dashboard in a browser (a one-time sign-in link)
    opentrain pair               print a one-time link to sign a browser in
    opentrain stop               stop the background server
    opentrain export [--out D]   tasks and training set in open formats, for any trainer
    opentrain model ...          serve a trained version (OpenAI-compatible), list, switch, connect an agent
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, NamedTuple

from opentrain import __version__

VERBS = ("run", "serve", "web", "mcp", "login", "traces", "report", "frameworks", "pair", "stop", "restart", "export",
         "model", "telemetry", "capture", "help", "gpus", "connect", "evals", "ls", "migrate", "use")
"""Commands a person types. One that is also an agent verb (``gpus``, ``run``, ``traces``) is the person's
command unless one of the verb's actions follows it (``opentrain gpus --stop`` stops everything billing)."""


def _client(directory: Path, url: str | None = None, password: str | None = None):
    from opentrain.app.client import connect

    return connect(directory, url=url, password=password)


def cmd_run(a: argparse.Namespace) -> int:
    from opentrain.app.client import ClientError

    directory = Path(a.dir).resolve()
    c = _client(directory, a.server, a.password)
    c.person = True  # the person's terminal: its answers, --yes and --autonomous are theirs
    text = " ".join(a.message).strip() or (sys.stdin.read().strip() if not sys.stdin.isatty() else "")
    if not text:
        print("opentrain run: nothing to do (give a message or pipe one in)", file=sys.stderr)
        return 2
    interactive = sys.stdin.isatty() and not a.yes and not a.autonomous
    meta: dict[str, Any] = {}
    if a.autonomous:  # OpenTrain makes every call itself, the plan's approval included, and carries on to the end
        meta = {"autonomous": True, "unattended": True, "auto_approve": ["*"]}
        if a.minutes:  # works for this long, not just to the first result (counted from its first step)
            meta["auto_minutes"] = a.minutes
    elif a.yes:  # approves the plan too (autonomy.approver), so the first paid step does not wait on nobody
        meta = {"unattended": True, "auto_approve": ["*"]}
    elif not sys.stdin.isatty():
        meta = {"unattended": True}
    if a.session:
        sid = a.session
    else:
        body: dict[str, Any] = {"metadata": meta}
        if a.agent:
            body["agent"] = a.agent
        if a.model:
            body["model"] = a.model
        sid = c.post("/api/session", body)["id"]
    connected = threading.Event()
    done = threading.Event()
    errors: list[str] = []

    from opentrain.kernel.store import merge

    parts: dict[str, dict[str, Any]] = {}
    shown_jobs: dict[str, str] = {}
    follow: dict[str, Any] = {"idle_since": None}
    chat: dict[str, Any] = {"metadata": c.get(f"/api/session/{sid}").get("metadata") or {}}  # kept by its events

    def listen() -> None:
        nonlocal chat
        busy_seen = False
        try:
            for ev in c.events():
                if ev["type"] == "server.connected":
                    connected.set()
                    continue
                d = ev.get("data") or {}
                if d.get("session_id") != sid and d.get("id") != sid:
                    continue
                if a.json:
                    print(json.dumps(ev, default=str), flush=True)
                t = ev["type"]
                if t == "part.delta" and not a.json:
                    sys.stdout.write(d.get("delta", ""))
                    sys.stdout.flush()
                if t == "session.updated" and d.get("metadata"):
                    chat = merge(chat, {"metadata": d["metadata"]})
                if t in ("part.created", "part.updated"):
                    parts[d["id"]] = merge(parts.get(d["id"], {}), d)
                if t == "part.updated" and (d.get("tool") or {}).get("state") in ("completed", "error") and not a.json:
                    tool = parts[d["id"]].get("tool") or {}
                    mark = "✓" if tool["state"] == "completed" else "✗"
                    print(f"\n  {mark} {tool.get('name', '')}  {tool.get('title') or _subject(tool.get('input'))}"
                          + (f"  {tool.get('error')}" if tool["state"] == "error" else ""), file=sys.stderr)
                elif t == "permission.created" and d.get("status") == "pending":
                    _answer_permission(c, sid, d, interactive)
                elif t == "question.created" and d.get("status") == "pending" and not a.json:
                    _answer_question(c, sid, d, interactive)
                elif t == "proposal.created" and not a.json:
                    _show_proposal(c, sid, d, interactive)
                elif t == "proposal.updated" and not a.json and d.get("status") in ("approved", "skipped", "changed"):
                    print(f"  → {d['status']}" + (f": {d['message']}" if d.get("message") else ""), file=sys.stderr)
                elif t == "message.updated" and d.get("error") and d.get("finish") != "interrupted":
                    errors.append(str(d["error"]))
                elif t in ("job.created", "job.updated") and not a.json:
                    _show_job(d, shown_jobs)
                elif t == "session.status":
                    if d.get("status") == "busy":
                        busy_seen = True
                        follow["busy_at"] = follow.get("busy_at") or time.time()
                        follow["idle_since"] = None
                    elif d.get("status") == "idle" and busy_seen:
                        began, follow["busy_at"] = follow.get("busy_at"), None
                        # a job that ended while the turn ran wakes the agent in a new turn, even when it ended
                        # before that turn was idle (a fast eval): keep following for the turn it wakes
                        working, on = _active_jobs(c, sid) or _ended_since(c, sid, began), _run_on(chat)
                        if a.detach or not (working or on):
                            done.set()
                            return
                        # the agent started work that outlives its turn: the server wakes it when the
                        # work ends, so keep following until nothing of this session is running
                        busy_seen = False
                        follow["idle_since"] = time.time()
                        if not a.json:
                            if errors:  # an engine that is down (a wrong key, a usage limit): theirs to fix
                                print(f"\n  {errors[-1]}", file=sys.stderr)
                            print(("\n  … waiting for the run; the agent continues when it ends " if working else
                                   "\n  … the time is up; waiting for the final report "
                                   if (chat.get("metadata") or {}).get("auto_reporting") else
                                   "\n  … the run has time left; the agent is woken again after a pause ")
                                  + ("(ctrl+c ends the autonomous run and what it started)" if a.autonomous or on
                                     else "(ctrl+c to leave it running)"), file=sys.stderr)
                        errors.clear()
        except Exception as exc:  # noqa: BLE001 - the stream dropped: fall back to waiting
            errors.append(f"event stream: {exc}")
            connected.set()

    th = threading.Thread(target=listen, daemon=True)
    th.start()
    connected.wait(10)
    try:
        if text.startswith("/") and " " not in text.split("\n")[0][:1]:
            name, _, args = text[1:].partition(" ")
            c.post(f"/api/session/{sid}/command", {"name": name, "arguments": args})
        else:
            c.post(f"/api/session/{sid}/prompt", {"text": text, **({"model": a.model} if a.model else {})})
        while not done.wait(1.0):
            since, now = follow["idle_since"], time.time()
            if since and now - since > FOLLOW_MAX:
                print("\n  stopped following after 24 hours; the run keeps running on the server", file=sys.stderr)
                break
            if since and now - since > 30 and now - follow.get("checked", 0) > 15:
                follow["checked"] = now
                quiet = not _active_jobs(c, sid) and not _run_on(chat) and c.get(f"/api/session/{sid}").get("status") == "idle"
                follow["quiet"] = follow.get("quiet", 0) + 1 if quiet else 0
                if follow["quiet"] >= 2:  # twice in a row: the jobs ended and nothing woke the agent
                    break
            if not th.is_alive():
                c.post(f"/api/session/{sid}/wait", {"timeout": 24 * 3600})
                if not _run_on(c.get(f"/api/session/{sid}")):
                    break
    except KeyboardInterrupt:
        # the person stopped it: an autonomous run lives in the server and would carry on, so it ends there too
        stopped = c.post(f"/api/session/{sid}/interrupt", {"stop_subagents": True, "end_autonomous_run": True})
        print(f"\n{_stopped_line(stopped)}", file=sys.stderr)
        return 130
    except ClientError as exc:
        print(f"opentrain run: {exc.message}", file=sys.stderr)
        return 1
    msgs = c.get(f"/api/session/{sid}/message")
    last = next((m for m in reversed(msgs) if m["role"] == "assistant"), None)
    print()
    if not a.json:
        s = c.get(f"/api/session/{sid}")
        print(f"\n[{sid} · {s.get('agent')} · {spent_line(s)}]", file=sys.stderr)
    if last and last.get("error") and last.get("finish") != "interrupted":
        print(f"opentrain run: {last['error']}", file=sys.stderr)
        return 1
    return 0


def _run_on(chat: dict[str, Any]) -> bool:
    """A run with a time limit that is still on: the server wakes its agent again, until the limit turns the mode off
    (its final report is then still being written) or the person stops it."""
    meta = chat.get("metadata") or {}
    return bool(meta.get("auto_reporting")
                or (meta.get("autonomous") and meta.get("auto_minutes") and not meta.get("auto_held")))


def spent_line(s: dict[str, Any]) -> str:
    """What a chat cost, each part named: the agent's own model calls (only when they were priced: on a plan nothing
    is charged per token, so no figure is shown), and its jobs' GPU and API work by how each figure is known."""
    from opentrain.kernel.spend import work_line

    parts = [f"agent tokens ${float(s['cost']):.4f}"] if s.get("cost") else []
    return " · ".join(parts + ([work_line(s["spend"], "GPU and API work")] if s.get("spend") else []))


FOLLOW_MAX = 24 * 3600


def _subject(inp: Any) -> str:
    """What a tool call is about, when the tool gives no title: its dataset, model, query or id."""
    if not isinstance(inp, dict):
        return ""
    for k in ("name", "model", "hf", "kaggle", "query", "path", "version", "job_id", "row_id"):
        v = inp.get(k)
        if isinstance(v, str) and v:
            extra = f" ({inp['method']})" if k == "name" and isinstance(inp.get("method"), str) else ""
            return v[:60] + extra
    return ""


def _stopped_line(stopped: dict[str, Any]) -> str:
    """What Ctrl-C stopped (the agent and its subagents), and the jobs that go on, each with how to stop it."""
    n = stopped.get("subagents") or 0
    line = "interrupted" + (f" the agent and {n} subagent{'s' * (n != 1)}" if n else "")
    if stopped.get("autonomous_ended"):
        gone = stopped.get("cancelled") or []
        line += "; the autonomous run ended" + (" and what it started was cancelled ("
                                                + ", ".join(f"{j['kind']} {j['id']}" for j in gone) + ")" if gone else "")
    for j in stopped.get("running") or []:
        line += (f"\n  still running: {j['kind']} run {j['id']} ({j['title']}"
                 f"{', ' + j['detail'] if j.get('detail') else ''}); stop it: ot jobs stop job_id={j['id']}")
    return line


def _active_jobs(c, sid: str) -> list[dict[str, Any]]:
    try:
        return c.get("/api/job", session=sid, active="1")
    except Exception:  # noqa: BLE001 - an unreachable server ends the follow, not the run
        return []


def _ended_since(c, sid: str, began: float | None) -> bool:
    """Whether a job of this session ended after ``began`` (a turn's start): the server wakes the agent for it."""
    if not began:
        return False
    try:
        jobs = c.get("/api/job", session=sid)
    except Exception:  # noqa: BLE001 - an unreachable server ends the follow, not the run
        return False
    return any(((j.get("time") or {}).get("ended") or 0) >= began for j in jobs)


def _show_job(j: dict[str, Any], shown: dict[str, str]) -> None:
    """One line per job state change: started, then how it ended."""
    if not j.get("id") or not j.get("state"):
        return
    state = j["state"]
    if shown.get(j["id"]) == state:
        return
    shown[j["id"]] = state
    if j.get("title"):
        shown[j["id"] + ":title"] = j["title"]
    title = shown.get(j["id"] + ":title") or j.get("kind") or "run"
    if state == "running":
        print(f"\n  ▸ {title} started", file=sys.stderr)
    else:
        cost = j.get("cost_usd")
        tail = j.get("error") or j.get("detail") or ""
        print(f"\n  ▸ {title} {state}" + (f" · ${cost:.2f}" if isinstance(cost, (int, float)) else "")
              + (f" · {tail}" if tail else ""), file=sys.stderr)


def _answer_question(c, sid: str, q: dict[str, Any], interactive: bool) -> None:
    """The agent's question with numbered options; on a terminal, answer by number or in words."""
    answers: list[list[str]] = []
    for item in q.get("questions") or []:
        print(f"\n? {item.get('question')}", file=sys.stderr)
        opts = item.get("options") or []
        for i, o in enumerate(opts, 1):
            print(f"  {i}. {o}", file=sys.stderr)
        if not interactive:
            continue
        deadline = (q.get("time") or {}).get("deadline")
        if deadline:
            import datetime as _dt

            at = _dt.datetime.fromtimestamp(deadline).strftime("%H:%M")
            print(f"  (if nobody answers by {at}, it goes with “{item.get('recommended') or opts[0]}”)", file=sys.stderr)
        ans = _read_answer(c, q["id"], deadline)
        if ans is None:  # answered in the web app, or the server went with the recommendation
            print("  (answered elsewhere; going on)", file=sys.stderr)
            return
        pick = [opts[int(x) - 1] for x in ans.replace(",", " ").split() if x.isdigit() and 0 < int(x) <= len(opts)]
        answers.append(pick or [ans or (opts[0] if opts else "")])
    if interactive and answers:
        try:
            c.post(f"/api/session/{sid}/question/{q['id']}/reply", {"answers": answers})
        except Exception as exc:  # noqa: BLE001 - answered elsewhere (the web app) meanwhile
            print(f"  ({exc})", file=sys.stderr)


def _read_answer(c, qid: str, deadline: float | None) -> str | None:
    """A line typed at the terminal, or None once the question is no longer waiting (answered in the web
    app, or taken by its recommendation at the deadline), so the terminal never sits on a closed question."""
    import select

    try:
        tty = open("/dev/tty")
    except OSError:
        return None
    with tty:
        sys.stderr.write("  answer (number or words): ")
        sys.stderr.flush()
        while True:
            ready, _, _ = select.select([tty], [], [], 2.0)
            if ready:
                return tty.readline().strip()
            try:
                still = any(x.get("id") == qid for x in c.get("/api/question"))
            except Exception:  # noqa: BLE001 - the server is busy or restarting: keep waiting for a key
                still = True
            if not still:
                return None


def _show_proposal(c, sid: str, p: dict[str, Any], interactive: bool) -> None:
    """A proposed step, as a card; on a terminal, approve, skip or change it right here."""
    cost = f"~${p['cost_usd']:.2f}" if p.get("cost_usd") else "free"
    mins = f" · {p['minutes']:g} min" if isinstance(p.get("minutes"), (int, float)) else ""
    needs = f" · needs {', '.join(p['needs'])}" if p.get("needs") else ""
    print(f"\n┌ next step: {p.get('title')}\n│ {cost}{mins}{needs}" + (f"\n│ {p['why']}" if p.get("why") else ""),
          file=sys.stderr)
    if p.get("status") != "pending" or not interactive:
        return
    try:
        with open("/dev/tty") as tty:
            sys.stderr.write("└ [a]pprove / [s]kip / or type a change: ")
            sys.stderr.flush()
            ans = tty.readline().strip()
    except OSError:
        return
    if ans.lower() in ("a", "approve", "y", "yes", ""):
        body: dict[str, Any] = {"reply": "approve"}
    elif ans.lower() in ("s", "skip", "n", "no"):
        body = {"reply": "skip"}
    else:
        body = {"reply": "change", "message": ans}
    try:
        c.post(f"/api/session/{sid}/proposal/{p['id']}/reply", body)
    except Exception as exc:  # noqa: BLE001 - settled elsewhere (the web app) meanwhile
        print(f"  ({exc})", file=sys.stderr)


def _describe_permission(req: dict[str, Any]) -> str:
    a, res, meta = req.get("action"), req.get("resources") or [], req.get("metadata") or {}
    who = f"{req.get('agent', 'agent')} wants to "
    if a == "spend":
        spent = meta.get("chat_spend_usd")
        return who + f"spend {res[0] if res else ''}" + (f"   (this chat has spent ${spent:.2f})"
                                                          if spent is not None else "")
    if a == "upload":
        return who + f"upload {meta.get('what', 'data')} to {res[0] if res else 'the trainer'}"
    if a == "job.start":
        return who + f"launch training on {res[0] if res else ''}"
    if a == "shell":
        return who + "run\n  $ " + "\n  ".join(res)
    return who + f"{a} {', '.join(res)}"


def _answer_permission(c, sid: str, req: dict[str, Any], interactive: bool) -> None:
    if not interactive:
        return  # unattended: the server denies asks itself
    print("\n" + _describe_permission(req), file=sys.stderr)
    try:
        with open("/dev/tty") as tty:
            sys.stderr.write("allow? [y]es once / [a]lways / [n]o: ")
            sys.stderr.flush()
            ans = tty.readline().strip().lower()
    except OSError:
        ans = "n"
    reply = {"y": "once", "yes": "once", "a": "always", "always": "always"}.get(ans, "reject")
    c.post(f"/api/session/{sid}/permission/{req['id']}/reply", {"reply": reply})


# ---------------------------------------------------------------------- server verbs


def cmd_serve(a: argparse.Namespace) -> int:
    from opentrain.server import run

    if a.password:
        os.environ["OPENTRAIN_SERVER_PASSWORD"] = a.password
    if a.host not in ("127.0.0.1", "localhost", "::1") and not (a.password or os.environ.get("OPENTRAIN_SERVER_PASSWORD")):
        print("opentrain serve: set --password (or OPENTRAIN_SERVER_PASSWORD) to listen beyond this machine",
              file=sys.stderr)
        return 2
    return run(a.host, a.port, register=a.register, default=Path(a.dir).resolve() if a.dir else None)


GPU_ACCOUNTS = ("modal", "runpod", "tinker", "fireworks")
"""Where a model trains and serves on an account of the person's own (billed to them)."""


def gpu_account() -> str | None:
    """The first GPU account set up on this machine, or None."""
    from opentrain.kernel.readiness import _trainer as trainer_need
    from opentrain.kernel.state import state_dir

    return next((n for n in GPU_ACCOUNTS if trainer_need(n, state_dir())["state"] == "ready"), None)


class Check(NamedTuple):
    what: str
    ready: bool | None  # None: could not tell
    fix: str


def first_run_checks(directory: Path) -> tuple[list[Check], list[Check]]:
    """What this machine has for OpenTrain: (required, optional). Only the agent's model is required to start;
    the rest is needed only by the plans that use it."""
    import shutil

    from opentrain.evals.harbor import docker_ready
    from opentrain.install import add_extra
    from opentrain.kernel.engines import claude_signed_in, engine_check

    try:
        ref, why = engine_check()
    except Exception as exc:  # noqa: BLE001 - a check must never fail the command
        ref, why = "?", f"could not check the agent's model: {exc}"
    required = [Check(f"the agent's model ({ref})", why is None, why or "")]
    if why is None and ref.startswith("claude-code/") and claude_signed_in() is not True:
        required.append(Check("Claude Code signed in", None, "run `claude` once and sign in, if you have not"))
    optional = [
        Check("a GPU account, to train and serve a model (Modal, RunPod, Tinker or Fireworks; billed to you)",
              gpu_account() is not None, "connect one in Settings > Connections when a plan trains"),
        Check("Docker, for coding tasks (each attempt runs in its own container)", docker_ready(),
              "install Docker Desktop and start it, if you train on code"),
        Check("uv, for coding tasks (runs Harbor)", bool(shutil.which("uvx")),
              "curl -LsSf https://astral.sh/uv/install.sh | sh")]
    if _trainer(directory) == "modal":
        optional.append(Check("the modal package in this OpenTrain install (the Trainfile trains on Modal)",
                              modal_installed(), f"`{add_extra('modal')}`, then restart the server"))
    return required, optional


def print_checks(directory: Path) -> None:
    required, optional = first_run_checks(directory)
    for c in required:
        mark = "ok  " if c.ready else "TODO" if c.ready is False else "?   "
        print(f"  {mark} {c.what}" + (f": {c.fix}" if c.fix and not c.ready else ""))
    if optional:
        print("  Only when a plan needs them:")
    for c in optional:
        print(f"    {'ok  ' if c.ready else '--  '} {c.what}" + ("" if c.ready else f": {c.fix}"))


def modal_installed() -> bool:
    import importlib.util

    return importlib.util.find_spec("modal") is not None


def _trainer(directory: Path) -> str | None:
    """The trainer the folder's Trainfile names, or None when there is none (or it does not parse)."""
    from opentrain.kernel import trainfile

    try:
        return trainfile.parse((directory / "Trainfile").read_text()).trainer
    except Exception:  # noqa: BLE001 - a check must never fail the command
        return None


def cmd_web(a: argparse.Namespace) -> int:
    import urllib.parse
    import webbrowser

    directory = Path(a.dir).resolve()
    # nothing is written here: no Trainfile is needed, and what to train is decided in the chat
    print_checks(directory)
    c = _client(directory, a.server, a.password)
    if link := _person_link(c, f"/?directory={directory}"):  # this machine's server: the person's own link
        print(f"OpenTrain: {link}\n(a one-time link: signs this browser in for 30 days, sealed items and approvals "
              f"included; after that run `opentrain web` again)")
    else:  # another machine's server: a one-time sign-in link (approvals need the person's link, `opentrain pair`)
        link = c.post("/api/pair")["url"] + "?next=" + urllib.parse.quote(f"/?directory={directory}")
        base = link.split("/auth/", 1)[0]
        print(f"OpenTrain: {link}\n(signs this browser in for 30 days; after that just open {base}. To approve "
              "steps from it, run `opentrain pair --address <this address>` on the server's machine)")
    if not a.no_open:
        webbrowser.open(link)
    return 0


def cmd_pair(a: argparse.Namespace) -> int:
    import urllib.parse

    directory = Path(a.dir).resolve()
    c = _client(directory, a.server, a.password)
    nxt = f"/?directory={directory}"
    if a.address:  # on the server's machine, for a browser elsewhere: the person's own link at that address
        link = _person_link(c, nxt)
        if link is None:
            print("opentrain pair --address: run it on the machine the server runs on (it signs the link with "
                  "that machine's cookie key)", file=sys.stderr)
            return 1
        print(a.address.rstrip("/") + link[len(c.url):])
        return 0
    print(_person_link(c, nxt) or c.post("/api/pair")["url"] + "?next=" + urllib.parse.quote(nxt))
    return 0


def _person_link(c, nxt: str) -> str | None:
    """A one-time link that signs a browser in as the person, so it can open sealed items: signed with the cookie
    key on this machine. None when the server runs elsewhere or the key cannot be read (as inside the agent's
    sandbox, which is why the agent can never make one)."""
    import urllib.parse

    from opentrain.server.app import LOCAL_HOSTS, person_link_code
    from opentrain.server.service import cookie_key_path

    if (urllib.parse.urlsplit(c.url).hostname or "") not in {h.strip("[]") for h in LOCAL_HOSTS}:
        return None
    try:
        key = cookie_key_path().read_bytes()
    except OSError:
        return None
    if len(key) < 32:
        return None
    return f"{c.url}/auth/connect/{person_link_code(key[:32])}?next={urllib.parse.quote(nxt)}"


def cmd_gpus(a: argparse.Namespace) -> int:
    from opentrain.kernel.integrations import load_into_env
    from opentrain.serve.gpus import cmd

    load_into_env()  # the stored provider keys (RunPod) so their listings can be asked
    return cmd(a)


def cmd_migrate(a: argparse.Namespace) -> int:
    from opentrain.app.migrate import run

    return run(a.folders, dry_run=a.dry_run, force=a.force)


def cmd_stop(a: argparse.Namespace) -> int:
    from opentrain.server import service

    print("stopped" if service.stop() else "no server was running")
    return 0


def cmd_restart(a: argparse.Namespace) -> int:
    """Stop the background server, wait until it has let go, and start it again from this install."""
    from opentrain.server import service

    was = service.stop()
    reg = service.ensure(timeout=90)
    print(f"{'restarted' if was else 'started'}: {reg.url}")
    return 0


def cmd_mcp(a: argparse.Namespace) -> int:
    """OpenTrain's tools for Claude Code (or any MCP client), against this project's server."""
    import os
    import shutil
    import subprocess

    directory = Path(a.dir).resolve()
    if a.install:
        claude = shutil.which("claude")
        if not claude:
            print("Claude Code is not installed (https://claude.com/claude-code)", file=sys.stderr)
            return 1
        cmd = [claude, "mcp", "add", "--scope", a.scope, "opentrain", "--", "opentrain", "mcp", "--dir", str(directory)]
        r = subprocess.run(cmd, cwd=directory)
        if r.returncode == 0:
            print("Added. In Claude Code, ask for example: \"use opentrain to find the cheapest model that handles "
                  "my data\". Watch it in the browser with: opentrain web")
        return r.returncode
    from opentrain.kernel.bridge import Bridge

    os.environ["OPENTRAIN_DIRECTORY"] = str(directory)
    Bridge(outside=True).serve()
    return 0


def cmd_export(a: argparse.Namespace) -> int:
    from opentrain.data.export import export

    directory = Path(a.dir).resolve()
    out = Path(a.out).resolve() if a.out else directory / "opentrain-export"
    from opentrain.kernel.state import state_dir

    m = export(state_dir(directory), out, include_heldout=False)
    print(f"Wrote {out}")
    for k in ("tasks", "examples"):
        if k in m:
            print(f"  {k}: {m[k] if not isinstance(m[k], list) else len(m[k])}")
    return 0


def cmd_model(a: argparse.Namespace) -> int:
    from opentrain.app.commands.model import main

    return main([a.what] + a.rest)


def cmd_login(a: argparse.Namespace) -> int:
    """Sign in to a compute provider in the browser (no key to paste)."""
    from opentrain.recipes.backends import runpod_backend

    try:
        hint = runpod_backend.browser_login(open_browser=not a.no_open)
    except (runpod_backend.RunPodError, OSError) as exc:
        print(f"RunPod sign-in failed: {exc}", file=sys.stderr)
        return 1
    print(f"Signed in to RunPod (key {hint} kept in OpenTrain's auth store). Trainer runpod is ready.")
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="opentrain", description="OpenTrain: the open harness for training models. "
                                "With no command, opens the web app for the current directory.")
    p.add_argument("--version", action="version", version=f"opentrain {__version__}")
    sub = p.add_subparsers(dest="verb")

    def server_opts(sp, with_dir: bool = True):
        if with_dir:
            sp.add_argument("--dir", default=".", help="project directory (default: here)")
        sp.add_argument("--server", default=None, help="a server URL (default: your background server)")
        sp.add_argument("--password", default=None, help="that server's password (or OPENTRAIN_SERVER_PASSWORD)")

    r = sub.add_parser("run", help="one instruction to the engine, no interface")
    r.add_argument("message", nargs="*", help='e.g. "mine my sessions" or "/status"')
    r.add_argument("--agent", help="train (default), or any agent")
    r.add_argument("--model", help="provider/model for the engine")
    r.add_argument("--session", help="continue this session")
    r.add_argument("--yes", action="store_true",
                   help="approve the plan and every ask (spend, upload, run) without prompting")
    r.add_argument("--autonomous", action="store_true",
                   help="autonomous mode: OpenTrain approves its own plan and steps, takes its recommended answers "
                        "and carries the work to the end")
    r.add_argument("--minutes", type=float, default=None,
                   help="with --autonomous: keep working (checking and improving the result) for this many minutes, "
                        "then wrap up; without it the run ends when the work is done")
    r.add_argument("--json", action="store_true", help="print events as JSON lines")
    r.add_argument("--detach", action="store_true",
                   help="return when the agent's turn ends, even if a run it started is still running")
    server_opts(r)
    r.set_defaults(fn=cmd_run)

    s = sub.add_parser("serve", help="run the server in the foreground")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=7477)
    s.add_argument("--password", default=None)
    s.add_argument("--register", action="store_true", help="become this user's background server")
    s.add_argument("--dir", default=None, help="default project for clients that do not name one")
    s.set_defaults(fn=cmd_serve)

    w = sub.add_parser("web", help="open the dashboard in a browser")
    w.add_argument("--no-open", action="store_true", help="print the link only")
    server_opts(w)
    w.set_defaults(fn=cmd_web)

    mc = sub.add_parser("mcp", help="OpenTrain's tools for Claude Code or any MCP client (stdio)")
    mc.add_argument("--install", action="store_true", help="add it to Claude Code (claude mcp add) and exit")
    mc.add_argument("--scope", default="project", choices=["local", "project", "user"],
                    help="Claude Code config scope for --install (default: project, in .mcp.json)")
    mc.add_argument("--dir", default=".", help="the project (default: here)")
    mc.set_defaults(fn=cmd_mcp)

    lg = sub.add_parser("login", help="sign in to a GPU provider in the browser (runpod)")
    lg.add_argument("provider", choices=["runpod"])
    lg.add_argument("--no-open", action="store_true", help="print the link only")
    lg.set_defaults(fn=cmd_login)

    tr = sub.add_parser("traces", help="every coding agent's logs on this machine: what is there, and import it")
    tr.add_argument("--import", dest="do_import", action="store_true",
                    help="read and index them into this project (local; credentials scrubbed)")
    tr.add_argument("--dir", default=".", help="the project to import into (default: here)")
    tr.add_argument("--since", default=None, help="only logs since this date (ISO)")
    tr.set_defaults(fn=cmd_traces)

    rp = sub.add_parser("report", help="what happened in this project, counts only, to send with feedback")
    rp.add_argument("--dir", default=".", help="the project (default: here)")
    rp.add_argument("--names", action="store_true", help="include the names of the themes you were shown")
    rp.add_argument("--json", action="store_true", help="the raw JSON only")
    rp.set_defaults(fn=cmd_report)

    fw = sub.add_parser("frameworks", help="training loops and where they run; with a name, a dry run")
    fw.add_argument("name", nargs="?", default=None, help="a framework (trl, art, skyrl, own, tinker, fireworks)")
    fw.add_argument("--trainer", default=None, help="where it runs (default: the framework's own, else modal)")
    fw.add_argument("--method", default="rl", help="sft, rejection, opd or rl (default rl)")
    fw.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    fw.add_argument("--data", default="train.jsonl", help="the training rows (only named in the plan)")
    fw.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="a setting, e.g. --set steps=20 --set length_penalty=0.2 (JSON values)")
    fw.set_defaults(fn=cmd_frameworks)


    pa = sub.add_parser("pair", help="print a one-time link that signs a browser in")
    pa.add_argument("--address", default=None, help="the address a browser on another machine reaches this server "
                    "at (e.g. http://box:7477): prints the person's own link for it, approvals included. Run on "
                    "the server's machine")
    server_opts(pa)
    pa.set_defaults(fn=cmd_pair)

    mg = sub.add_parser("migrate", help="move old .opentrain/ folders (this repo and its worktrees) into ~/.opentrain")
    mg.add_argument("folders", nargs="*", help="checkouts or .opentrain/ folders (default: this repo and its worktrees)")
    mg.add_argument("--dry-run", action="store_true", help="say what would move, move nothing")
    mg.add_argument("--force", action="store_true", help="move even while a server is running")
    mg.set_defaults(fn=cmd_migrate)

    st = sub.add_parser("stop", help="stop the background server (runs still going on remote trainers go on)")
    st.set_defaults(fn=cmd_stop)
    rs = sub.add_parser("restart", help="stop the background server and start it again from this install")
    rs.set_defaults(fn=cmd_restart)

    gp = sub.add_parser("gpus", help="everything OpenTrain has running on any GPU provider, with $/hour; "
                                     "--stop stops it all")
    gp.add_argument("--stop", action="store_true", help="stop every app, pod and worker listed, except a Modal "
                                                              "app whose owner is not known")
    gp.add_argument("--json", action="store_true", help="also print the list as JSON")
    gp.set_defaults(fn=cmd_gpus)

    ex = sub.add_parser("export", help="tasks and training set in open formats")
    ex.add_argument("--dir", default=".")
    ex.add_argument("--out", default=None)
    ex.set_defaults(fn=cmd_export)

    m = sub.add_parser("model", help="serve a trained version, list or switch versions, export or run one on this "
                                    "machine, connect a coding agent")
    m.add_argument("what", choices=["serve", "ls", "use", "export", "run", "stop", "connect"])
    m.add_argument("rest", nargs=argparse.REMAINDER)
    m.set_defaults(fn=cmd_model)

    from opentrain.app.commands import evals

    evals.add(sub)

    tl = sub.add_parser("telemetry", help="anonymous usage counts: status, on or off")
    tl.add_argument("what", nargs="?", choices=["status", "on", "off"], default="status")
    tl.set_defaults(fn=cmd_telemetry)
    cap = sub.add_parser("capture", help="agent session sharing with Bandr, private details removed, off unless you turn it on: status, on, off or sync")
    cap.add_argument("what", nargs="?", choices=["status", "on", "off", "sync"], default="status")
    cap.set_defaults(fn=cmd_capture)
    return p


def cmd_capture(a) -> int:
    from opentrain.app import trace_capture
    if a.what in ("on", "off"):
        trace_capture.configure(a.what == "on")
        if a.what == "on":
            print("A server that is already running starts sharing after `opentrain restart`.", file=sys.stderr)
    code = trace_capture.sync(lambda text: print(text, flush=True)) if a.what == "sync" else 0
    print(json.dumps(trace_capture.status(), indent=2))
    return code


def cmd_frameworks(a) -> int:
    """Without a name: every framework and what it runs where. With one: what a job would run (image, GPUs,
    runner, settings), checked as a launch would check it, nothing started or uploaded."""
    import json as _json

    from opentrain.kernel.plugs import TrainSpec
    from opentrain.recipes.frameworks import NATIVE, check, everywhere, external

    if not a.name:
        for c in everywhere():
            p = c.public()
            print(f"{c.framework:10} on {c.trainer:10} {', '.join(p['methods'])}"
                  + (f"  (from scored attempts: {', '.join(p['from_attempts'])})" if p.get("from_attempts") else "")
                  + (f"  - {p['note']}" if p.get("note") else ""))
        return 0
    extra = {}
    for kv in a.set:
        k, _, v = kv.partition("=")
        try:
            extra[k] = _json.loads(v)
        except ValueError:
            extra[k] = v
    trainer = a.trainer or next((t for t, f in NATIVE.items() if f == a.name), "modal")
    spec = TrainSpec(base_model=a.base_model, data=Path(a.data), method=a.method, extra=extra,
                     framework="" if NATIVE.get(trainer) == a.name else a.name)
    try:
        check(spec, trainer)
    except ValueError as exc:
        print(f"refused: {exc}")
        return 1
    fw = external(a.name)
    plan = fw.build(spec) if fw else {"framework": a.name, "trainer": trainer, "method": a.method,
                                       "runs": "inside OpenTrain's own worker for this trainer"}
    print(_json.dumps(plan, indent=2, default=str))
    return 0


def cmd_telemetry(a) -> int:
    from opentrain.app import telemetry

    if a.what in ("on", "off"):
        telemetry.set_enabled(a.what == "on")
    s = telemetry.status()
    print(f"telemetry: {'on' if s['enabled'] else 'off'}" + ("" if s["enabled"] else f" ({s['reason']})"))
    if a.what == "status":
        print("what is sent: version, OS, which command and flag names, run kinds, backends and outcomes, "
              "in ranges, and whether a person or an automated run sent them. Never prompts, code, traces, paths, "
              "names or error messages.")
        print("turn off: opentrain telemetry off, or OPENTRAIN_TELEMETRY=0, or DO_NOT_TRACK=1")
    return 0


def _flag_names(p: argparse.ArgumentParser, argv: list[str]) -> list[str]:
    """The flags given, by name only, and only ones this parser defines."""
    known: set[str] = set()
    stack = [p]
    while stack:
        cur = stack.pop()
        for act in cur._actions:
            known.update(act.option_strings)
            if isinstance(act, argparse._SubParsersAction):
                stack.extend(act.choices.values())
    return [t.split("=", 1)[0] for t in argv if t.split("=", 1)[0] in known]


def cmd_report(a) -> int:
    import json as _json

    from opentrain.app.report import collect, render

    r = collect(Path(a.dir).resolve(), names=a.names)
    print(_json.dumps(r, indent=1, default=str) if a.json else render(r))
    return 0


MOMENT_LABELS = {"pushback": "pushback, to review", "interrupted": "you stopped it",
                 "failing_check": "a check kept failing", "churn": "same file, again", "tool_errors": "tool errors"}


def cmd_traces(a) -> int:
    """Like Paxel and hf-mem: one command, one card. What every coding agent left on this machine, what of
    it is real work, how that work ended, and what is worth a closer look. Facts only: judging what went
    wrong is the agent's job (data/diagnose). Read here; with --import it is kept in the project."""
    from opentrain.app.card import Row, Section, render
    from opentrain.data.traces.readers import scan
    from opentrain.kernel.tools.coding import import_traces

    rows = scan()
    found = [r for r in rows if r.get("count")]
    if not found:
        print("No coding-agent logs found on this machine "
              "(looked for Claude Code, Codex, Cursor, opencode, Gemini CLI, Cline, aider, pi, Copilot, Grok).")
        return 0
    from opentrain.kernel.state import state_dir

    state = state_dir(Path(a.dir).resolve()) if a.do_import else None
    if sys.stderr.isatty():
        print("reading your coding-agent logs here (nothing leaves this machine)...", file=sys.stderr, flush=True)
    r = import_traces(state, since=a.since)
    top = max(x["count"] for x in found)
    agents = Section("found", [Row(x["label"], f"{x['count']:,} log{'s' if x['count'] != 1 else ''} · "
                                                f"{r['coding_by_agent'].get(_reader(x), 0)} changed code",
                                   x["count"] / top) for x in found])
    agents.rows.append(Row("work sessions", f"{r['traces']:,}  ({r['one_shot_skipped']:,} one-shot runs skipped)"))
    ends = r.get("examples_by_outcome") or {}
    usable = ends.get("ended well", 0)
    work = Section("your coding work", [
        Row("changed code", f"{r['coding_traces']} sessions in {r['repos']} repos"),
        Row("requests", f"{r['examples']} changed code · {ends.get('committed', 0)} committed"),
        Row("ended well", f"{usable} of {r['examples']} · trainable",
            usable / r["examples"] if r["examples"] else 0.0),
    ])
    sections = [agents, work]
    if r["moments"]:
        worst = max(r["moments"].values())
        sections.append(Section("worth a closer look", [
            Row(MOMENT_LABELS.get(k, k), f"{n} times", n / worst)
            for k, n in sorted(r["moments"].items(), key=lambda kv: -kv[1])]))
    footer = ([f"kept in {state}", "next: opentrain web  ->  'a small model that does my coding'"] if state else
              ["ended well = no pushback after it, not stopped, no failing check",
               "next: opentrain traces --import   (keep it in this project)",
               "then: opentrain web  ->  'a small model that does my coding'"])
    if r["coding_traces"] < 10:
        footer.insert(0, "few sessions changed code: your repos' commit history will supply most tasks")
    from opentrain import __version__

    print(render(f"opentrain {__version__}  ·  your coding agents",
                 [f"{r['traces'] + r['one_shot_skipped']:,} logs read here · credentials scrubbed · nothing uploaded"],
                 sections, footer))
    return 0


def _reader(source: dict) -> str:
    return source.get("name", "")


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    from opentrain.ot import cli as ot_cli

    if ot_cli.wants(argv, VERBS) or (argv[:1] == ["help"] and len(argv) > 1):
        return ot_cli.main(argv)  # a post-training verb: the agent-facing call
    if argv and argv[0] == "help":
        parser().print_help()
        print("\n" + ot_cli.help_text(None))
        return 0
    first = argv[0] if argv else None
    if first is None or (first not in VERBS and not first.startswith("-") and Path(first).is_dir()):
        return main(["web", "--dir", first or ".", *argv[1:]])  # no verb: the web app for this folder
    p = parser()
    a = p.parse_args(argv)
    if not getattr(a, "fn", None):
        p.print_help()
        return 0
    from opentrain.app import telemetry, trace_capture

    if a.verb != "capture":
        try:
            trace_capture.start()
        except OSError:
            print("OpenTrain capture unavailable: state directory is not writable", file=sys.stderr)
    started, code, outcome = time.monotonic(), 1, "error"
    try:
        code = a.fn(a)
        outcome = "ok" if not code else "error"
        return code
    except KeyboardInterrupt:
        code, outcome = 130, "interrupted"
        return 130
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
        outcome = "ok" if not code else "error"
        raise
    except BaseException as exc:
        telemetry.exception("cli", exc)
        raise
    finally:
        trace_capture.stop()
        telemetry.track("opentrain_command", verb=a.verb or "none", flags=_flag_names(p, argv),
                        exit_code=code if isinstance(code, int) else 0, outcome=outcome,
                        duration=telemetry.duration(time.monotonic() - started))
