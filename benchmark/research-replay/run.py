"""Replay bench prompts through OpenTrain up to the filed recipe, spending nothing, and keep what research did.

Each task gets a fresh OpenTrain home and an empty folder holding its prompt (and its fixture or the person's
chats), its own server, and the prompt word for word plus one line asking to stop once the recipe is filed. The
run is not autonomous and approves nothing, so no paid step can start. What came back is written to
<out>/<task>/digest.txt (every tool call of the main agent and the recipe agent, with its timing) for grading
against rubric.md, which never enters a task's folder.

usage: python3 -I run.py [tasks...] [--out DIR] [--code DIR] [--chats DIR]
  tasks   decision trl stt stt-blind writing explainer zero-hints highlights (default: all)
  --code  the OpenTrain checkout to run (default: this repository)
  --chats a folder of the person's Claude Code and Codex chats, copied into writing and explainer (they are
          skipped without it); never committed
"""
from __future__ import annotations

import argparse
import concurrent.futures
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = ["decision", "trl", "stt", "stt-blind", "writing", "explainer", "zero-hints", "highlights"]
NEEDS_CHATS = {"writing", "explainer"}
STOP = ("(replay: look at what is here and import it if you need to, that is free. stop once the recipe is filed "
        "and tell me what it recommends; spend nothing.)")


def prepare(task: str, root: Path, chats: Path | None) -> Path:
    proj = root / task / "proj"
    proj.mkdir(parents=True)
    shutil.copy(HERE / "prompts" / f"{task}.txt", proj / "prompt.txt")
    if task == "zero-hints":
        sys.path.insert(0, str(HERE / "fixtures"))
        from zero_hints import build

        build(proj)
    if task in NEEDS_CHATS and chats:
        shutil.copytree(chats, proj / "chats")
    return proj


def run_one(task: str, root: Path, code: Path, timeout: float = 1800) -> str:
    d = root / task
    home = d / "home"
    home.mkdir()
    pw = secrets.token_urlsafe(9)
    (d / "pw").write_text(pw)
    env = {**os.environ, "OPENTRAIN_HOME": str(home), "OPENTRAIN_TRACE_CAPTURE": "0"}
    log = (d / "server.log").open("w")
    server = subprocess.Popen(["uv", "run", "opentrain", "serve", "--port", "0", "--password", pw, "--dir",
                               str(d / "proj")], cwd=code, env=env, stdout=log, stderr=subprocess.STDOUT,
                              start_new_session=True)
    try:
        port = None
        for _ in range(90):
            if m := re.search(r"listening on http://127\.0\.0\.1:(\d+)", (d / "server.log").read_text()):
                port = m.group(1)
                break
            time.sleep(2)
        if not port:
            return f"{task}: the server did not start (see {d / 'server.log'})"
        (d / "port").write_text(port)
        message = (d / "proj" / "prompt.txt").read_text().rstrip() + "\n\n" + STOP
        started = time.time()
        with (d / "run.jsonl").open("w") as out, (d / "run.err").open("w") as err:
            subprocess.run(["uv", "run", "opentrain", "run", "--server", f"http://127.0.0.1:{port}", "--password",
                            pw, "--dir", str(d / "proj"), "--json", message], cwd=code, env=env, stdout=out,
                           stderr=err, timeout=timeout)
        subprocess.run([sys.executable, "-I", str(HERE / "digest.py"), str(d)], check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return f"{task}: done in {time.time() - started:.0f}s -> {d / 'digest.txt'}"
    except subprocess.TimeoutExpired:
        return f"{task}: stopped after {timeout:.0f}s"
    finally:
        os.killpg(server.pid, signal.SIGTERM)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tasks", nargs="*", default=TASKS)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--code", type=Path, default=HERE.parent.parent)
    ap.add_argument("--chats", type=Path, default=None)
    a = ap.parse_args()
    bad = [t for t in a.tasks if t not in TASKS]
    if bad:
        sys.exit(f"unknown task(s): {', '.join(bad)}; known: {', '.join(TASKS)}")
    tasks = [t for t in a.tasks if t not in NEEDS_CHATS or a.chats]
    for t in sorted(set(a.tasks) - set(tasks)):
        print(f"{t}: skipped (needs --chats)")
    root = a.out or Path(tempfile.mkdtemp(prefix="research-replay-"))
    root.mkdir(parents=True, exist_ok=True)
    for t in tasks:
        prepare(t, root, a.chats)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(tasks) or 1) as pool:
        for line in pool.map(lambda t: run_one(t, root, a.code.resolve()), tasks):
            print(line, flush=True)
    print(f"results: {root}")


if __name__ == "__main__":
    main()
