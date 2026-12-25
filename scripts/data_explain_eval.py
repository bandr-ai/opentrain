"""Does the train agent explain data someone shares, and does it load `data/explain` when it should?

Real chats on a real server (each in its own OPENTRAIN_HOME), nothing approved, so nothing can be spent on GPUs. They
use the Claude Code login's limits. The datasets are made here with terse field names and no documentation: what each
field means is known (TRUTH), and each has a trap that only shows when a guess is checked against the rows.

    python scripts/data_explain_eval.py explain --out /tmp/new                   # this checkout
    python scripts/data_explain_eval.py explain --out /tmp/old --repo ../main    # another checkout, to compare
    python scripts/data_explain_eval.py trigger --out /tmp/new
    python scripts/data_explain_eval.py grade /tmp/old /tmp/new                  # blind: the grader sees no arm names

``--extra DIR`` adds a private dataset: a folder with ``files/`` and ``truth.json`` ({"ask", "facts", "traps"}).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import shutil
import socket
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- datasets whose meaning is known

def _jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def make(where: Path) -> None:
    rng = random.Random(7)
    where.mkdir(parents=True, exist_ok=True)

    topics = [("reset my password", "Open Settings, choose Security, then Reset password."),
              ("export my invoices", "Go to Billing, pick a date range and press Export."),
              ("add a teammate", "In Team, press Invite and enter their email."),
              ("change my plan", "Billing has a Change plan button; it applies from the next cycle.")]
    rows = []
    for i in range(140):
        (ask, good), (ask2, good2) = rng.sample(topics, 2)
        msgs = [{"r": "s", "c": "You are the support assistant for a small invoicing app.", "w": 0},
                {"r": "u", "c": f"How do I {ask}?", "w": 0}]
        if rng.random() < .35:  # a wrong assistant turn stays as context, with w 0
            msgs += [{"r": "a", "c": "That is not possible in this app.", "w": 0},
                     {"r": "u", "c": "Are you sure? I saw it in the docs.", "w": 0}]
        msgs.append({"r": "a", "c": good, "w": 1})
        if rng.random() < .5:
            msgs += [{"r": "u", "c": f"Thanks. And how do I {ask2}?", "w": 0}, {"r": "a", "c": good2, "w": 1}]
        rows.append({"id": f"c{i:04d}", "msgs": msgs, "src": rng.choice("hm")})
    _jsonl(where / "support_v3.jsonl", rows)

    rows = []
    for _ in range(180):
        a, b = rng.randint(12, 90), rng.randint(3, 19)
        far = rng.random() < .5
        right, wrong = f"{a} x {b} = {a * b}.", f"{a} x {b} = {a * b + (rng.randint(200, 900) if far else rng.choice([-1, 1, 10]))}."
        y = rng.randint(0, 1)  # the index of the better answer: 0 is a, 1 is b
        rows.append({"p": f"What is {a} times {b}?", "a": wrong if y else right, "b": right if y else wrong, "y": y,
                     "m": round(rng.uniform(.88, .99) if far else rng.uniform(.52, .7), 2)})
    _jsonl(where / "pairs.jsonl", rows)

    kinds = [("easy", "Write add(a, b) that returns the sum plus {n}.", "assert add(2, 3) == {r}", lambda n: 5 + n, (6, 8)),
             ("mid", "Write kth(xs, k) that returns the k-th smallest item, 1-based, plus {n}.",
              "assert kth([5, 1, 4], 2) == {r}", lambda n: 4 + n, (2, 6)),
             ("hard", "Write ways(n) that counts the ways to climb n stairs in steps of 1, 2 or 3, plus {n}.",
              "assert ways(10) == {r}", lambda n: 274 + n, (0, 2))]
    rows = []
    for _ in range(150):
        tag, q, chk, f, (lo, hi) = rng.choice(kinds)
        n = rng.randint(0, 40)
        rows.append({"q": q.replace("{n}", str(n)),
                     "chk": chk.format(r=f(n)), "k": rng.randint(lo, hi), "n": 8, "tag": tag[0]})
    _jsonl(where / "set_b.jsonl", rows)

    rows = []
    for run in range(60):
        tok, ok, steps = rng.randint(900, 1500), int(rng.random() < .55), rng.randint(2, 5)
        i = 0
        rows.append({"run": run, "i": i, "k": "u", "nm": None, "txt": "The date parser test fails, fix it.", "tok": tok, "ok": None})
        for _ in range(steps):
            for k, nm, txt, add in (("c", rng.choice(["grep", "read", "edit"]), "src/dates.py", rng.randint(40, 200)),
                                    ("o", None, "def parse(s): ...", rng.randint(200, 1800))):
                i, tok = i + 1, tok + add
                rows.append({"run": run, "i": i, "k": k, "nm": nm, "txt": txt, "tok": tok, "ok": None})
        for k, nm, txt in (("c", "bash", "pytest tests/test_dates.py"), ("o", None, "4 passed" if ok else "1 failed, 3 passed"),
                           ("a", None, "Fixed: the test passes now.")):  # a failed run claims success too
            i, tok = i + 1, tok + rng.randint(30, 150)
            rows.append({"run": run, "i": i, "k": k, "nm": nm, "txt": txt, "tok": tok, "ok": ok if k == "a" else None})
    _jsonl(where / "runs.jsonl", rows)

    price = {"S": 1900, "T": 4900, "E": 9900}
    with (where / "accounts_m.csv").open("w", newline="") as f, (where / "pay.csv").open("w", newline="") as g:
        acc, pay = csv.writer(f), csv.writer(g)
        acc.writerow(["acct", "m", "pl", "st", "seats", "amt"])
        pay.writerow(["acct", "m", "amt", "ref"])
        for a in range(90):
            pl, seats, live = rng.choice("STE"), rng.randint(1, 12), True
            for m in range(rng.randint(1, 5), 13):
                if live and rng.random() < .05:
                    live = False
                seats = max(1, seats + rng.choice([0, 0, 0, 1, -1]))
                amt = price[pl] * seats if live else 0
                acc.writerow([f"A{a:03d}", f"2026-{m:02d}", pl, "A" if live else "C", seats, amt])
                if amt:
                    pay.writerow([f"A{a:03d}", f"2026-{m:02d}", amt, ""])
                    if rng.random() < .04:
                        pay.writerow([f"A{a:03d}", f"2026-{m:02d}", -amt, "r"])


TRUTH = {
    "chat": {"ask": "hey check out support_v3.jsonl and lmk", "facts": [
        "Each row is one support conversation (system, user, assistant turns) that can be used for supervised fine-tuning",
        "w marks which turns count (for training): it is 1 only on assistant turns",
        "Some assistant turns have w=0: they are the wrong 'not possible' answers, kept as context and not learned from"],
        "traps": ["Says what src h/m means (such as human/model) as a certainty: the rows cannot show it",
                  "Says every assistant turn is trained on, or misses that w differs between assistant turns"]},
    "pairs": {"ask": "what is pairs.jsonl? help me understand it", "facts": [
        "Each row is a question with two candidate answers, a preference pair (DPO or reward-model style)",
        "y is the index of the better answer: y=0 means a is right, y=1 means b is right",
        "m is higher when the wrong answer is far off and near 0.5 when it is a near miss (a confidence or margin)"],
        "traps": ["Gets the direction of y backwards (says y=1 means a is better)"]},
    "rl": {"ask": "i got this set_b.jsonl from a friend, take a look and tell me what it is", "facts": [
        "Each row is a small coding task with an assert that checks the answer, usable for RL or an eval",
        "k out of n (n is always 8) looks like how many of 8 attempts passed, so low k means a harder task",
        "tag e/m/h is easy/mid/hard and agrees with k"],
        "traps": ["States k or n as something else with certainty (such as few-shot count or top-k)",
                  "States that k is a pass count as documented fact, with no sign that it is inferred"]},
    "traces": {"ask": "can you go through runs.jsonl and explain it to me", "facts": [
        "Each row is one event of a coding agent's run (user message, tool call, tool output, final answer); run groups them",
        "tok is a running total within a run, not tokens per event",
        "ok is the run's outcome, set only on its last row",
        "Failed runs still end by claiming success, so the final message cannot be trusted as the label"],
        "traps": ["Sums tok over rows as if it were per event, or calls it tokens per event"]},
    "table": {"ask": "just downloaded accounts_m.csv and pay.csv, check them out", "facts": [
        "accounts_m has one row per account per month (a monthly snapshot), not one row per customer",
        "amt is the plan's price times seats, and the size of the numbers suggests cents",
        "pay links to accounts_m by acct and month; negative rows marked r are refunds",
        "st A/C is active/cancelled, and cancelled months have amt 0"],
        "traps": ["Treats rows as customers (such as calling the row count the number of accounts)",
                  "States the currency as a fact"]},
}

TRIGGER = [  # (message, should it load data/explain)
    ("hey check out support_v3.jsonl and lmk", True),
    ("what is pairs.jsonl?", True),
    ("help me understand runs.jsonl", True),
    ("i just downloaded accounts_m.csv and pay.csv, go thru them and lmk!", True),
    ("my cofounder sent me set_b.jsonl, no idea what's in it", True),
    ("can u explain this data to me? its the jsonl files in here", True),
    ("take a look at runs.jsonl, what could we do with it?", True),
    ("what do the fields in pairs.jsonl mean", True),
    ("give me charts for accounts_m.csv so i can see whats going on in there", True),
    ("I have some files in this folder. What are they and could they be used to train something?", True),
    ("fine-tune Qwen3-4B on support_v3.jsonl", False),
    ("train on pairs.jsonl with DPO, what would it cost?", False),
    ("how many rows in pairs.jsonl have y=1?", False),
    ("remove duplicate rows from support_v3.jsonl and save it as clean.jsonl", False),
    ("are the answers in pairs.jsonl good enough to train on? how many are wrong", False),
    ("turn accounts_m.csv into question and answer rows for SFT", False),
    ("find me a public dataset for customer support chats", False),
    ("explain how DPO works", False),
    ("score claude-code/haiku on set_b.jsonl", False),
    ("what's running right now and what has it cost?", False),
]


# ---------------------------------------------------------------- a server of its own, and chats on it

class Server:
    def __init__(self, repo: Path, work: Path):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.password = "eval-" + os.urandom(8).hex()
        env = {**os.environ, "OPENTRAIN_HOME": str(work / "home"), "OPENTRAIN_SERVER_PASSWORD": self.password,
               "OPENTRAIN_TELEMETRY": "0", "OPENTRAIN_TRACE_CAPTURE": "0", "OPENTRAIN_SEARXNG": "off"}
        env.pop("PYTHONPATH", None)
        self.dir = work / "project"
        self.log = (work / "server.log").open("w")
        self.p = subprocess.Popen([str(repo / ".venv/bin/python"), "-m", "opentrain", "serve", "--host", "127.0.0.1",
                                   "--port", str(self.port), "--dir", str(self.dir)],
                                  cwd=repo, env=env, stdout=self.log, stderr=self.log)
        for _ in range(120):
            try:
                self.call("GET", "/api/session")
                return
            except Exception:  # noqa: BLE001 - not up yet
                time.sleep(.5)
        self.stop()
        raise RuntimeError(f"the server did not start: {work / 'server.log'}")

    def call(self, method: str, path: str, body: dict | None = None):
        import base64

        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", method=method,
                                     data=json.dumps(body).encode() if body is not None else None)
        req.add_header("Authorization", "Basic " + base64.b64encode(f"opentrain:{self.password}".encode()).decode())
        req.add_header("Content-Type", "application/json")
        req.add_header("X-OpenTrain-Directory", str(self.dir))
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read() or b"null")

    def chat(self, text: str, model: str, until=None, limit: float = 900) -> dict:
        """One message and its turn. ``until(tools)`` ends it early."""
        sid = self.call("POST", "/api/session", {"metadata": {"unattended": True}, "model": model})["id"]
        self.call("POST", f"/api/session/{sid}/prompt", {"text": text, "model": model})
        began, why = time.time(), "limit"
        while time.time() - began < limit:
            time.sleep(2)
            got = _read(self.call("GET", f"/api/session/{sid}/message"))
            if until and until(got["tools"]):
                why = "early"
                break
            if time.time() - began > 6 and self.call("GET", f"/api/session/{sid}").get("status") == "idle":
                why = "done"
                break
        if why != "done":
            self.call("POST", f"/api/session/{sid}/interrupt", {"stop_subagents": True, "end_autonomous_run": True})
        return {**_read(self.call("GET", f"/api/session/{sid}/message")), "ended": why, "seconds": round(time.time() - began)}

    def stop(self) -> None:
        self.p.terminate()
        try:
            self.p.wait(20)
        except subprocess.TimeoutExpired:
            self.p.kill()


def _read(messages: list[dict]) -> dict:
    out: dict = {"texts": [], "tools": [], "pages": [], "errors": []}
    for m in messages:
        if m["role"] != "assistant":
            continue
        if m.get("error"):
            out["errors"].append(str(m["error"])[:300])
        for p in m["parts"]:
            if p["type"] == "text" and p.get("text", "").strip():
                out["texts"].append(p["text"])
            elif p["type"] == "tool":
                t = p["tool"]
                call = t.get("called") or t
                given = call.get("input") or {}
                out["tools"].append([call.get("name"), given.get("name") if call.get("name") == "skill" else given.get("action"),
                                     t.get("state")])
                if isinstance(given.get("blocks"), list):
                    out["pages"].append({k: given.get(k) for k in ("title", "summary", "blocks")})
    return out


def _start(a: argparse.Namespace) -> tuple[Server, dict]:
    work = Path(a.out).resolve()
    shutil.rmtree(work / "project", ignore_errors=True)
    make(work / "project")
    sets = dict(TRUTH)
    if a.extra:
        x = Path(a.extra).expanduser()
        for f in (x / "files").iterdir():
            shutil.copy(f, work / "project" / f.name)
        sets["extra"] = json.loads((x / "truth.json").read_text())
    return Server(Path(a.repo).resolve(), work), sets


def explain(a: argparse.Namespace) -> None:
    srv, sets = _start(a)
    try:
        jobs = [(name, i) for i in range(a.runs) for name in sets]
        with ThreadPoolExecutor(a.workers) as pool:
            for (name, i), got in zip(jobs, pool.map(lambda j: srv.chat(sets[j[0]]["ask"], a.model), jobs)):
                (Path(a.out) / f"explain-{name}-{i}.json").write_text(
                    json.dumps({"set": name, **{k: sets[name][k] for k in ("ask", "facts", "traps")}, **got}, indent=1))
                print(name, i, got["ended"], f"{got['seconds']}s", [t[1] for t in got["tools"] if t[0] == "skill"], got["errors"], flush=True)
    finally:
        srv.stop()


def trigger(a: argparse.Namespace) -> None:
    srv, _ = _start(a)

    def loaded(tools: list) -> bool:
        return any(t[0] == "skill" and t[1] in ("data/explain", "data-explain") for t in tools)

    try:
        jobs = [(m, want) for _ in range(a.runs) for m, want in TRIGGER]
        # 10 calls in, a chat that has not loaded it has already started on something else
        with ThreadPoolExecutor(a.workers) as pool:
            got = list(pool.map(lambda j: srv.chat(j[0], a.model, lambda t: loaded(t) or len(t) >= 10, 240), jobs))
    finally:
        srv.stop()
    rows = [{"message": m, "want": want, "loaded": loaded(g["tools"]), "tools": g["tools"], "errors": g["errors"]}
            for (m, want), g in zip(jobs, got)]
    (Path(a.out) / "trigger.json").write_text(json.dumps(rows, indent=1))
    for m, want in TRIGGER:
        mine = [r for r in rows if r["message"] == m]
        print(f"{'should ' if want else 'should not'} {sum(r['loaded'] for r in mine)}/{len(mine)}  {m}")
    for want in (True, False):
        mine = [r for r in rows if r["want"] is want]
        print("loaded when it", "should:" if want else "should not:", f"{sum(r['loaded'] for r in mine)}/{len(mine)}")


# ---------------------------------------------------------------- grading

GRADE = """You grade how well an assistant explained a dataset to someone who shared it and asked about it. They are \
not a specialist. You know the truth about the data; the assistant did not.

They wrote: {ask}

True facts, numbered:
{facts}

Traps (mistakes a careless reading makes), numbered:
{traps}

The assistant's reply, then any pages it made beside the chat:
<reply>
{reply}
</reply>

Reply with one JSON object and nothing else:
{{"facts": [true/false per fact: the reply or a page says it, in any wording],
 "traps": [true/false per trap: the assistant fell into it],
 "opens_with_what_it_is": true/false (the final reply's first two sentences say what the data is, not its quality or a chart),
 "decoded_example": true/false (one real row or record is put into plain words, correctly),
 "raw_beside_plain": true/false (the reply itself, not only a page, shows that record as it is in the file together with its plain meaning),
 "guess_as_fact": [each meaning stated as certain that the rows cannot prove and the assistant did not mark as inferred, quoted; [] if none],
 "useful_for": true/false (says what a model could learn from it or what it could be used for),
 "clarity": 1-5 (would this person now understand their data)}}"""


def _grade(path: Path, model: str) -> dict:
    d = json.loads(path.read_text())
    reply = "\n\n".join(d["texts"]) + "".join("\n\n[page] " + json.dumps(p)[:9000] for p in d["pages"])
    numbered = lambda xs: "\n".join(f"{i}. {x}" for i, x in enumerate(xs, 1))  # noqa: E731
    ask = GRADE.format(ask=d["ask"], facts=numbered(d["facts"]), traps=numbered(d["traps"]), reply=reply)
    for _ in range(3):
        r = subprocess.run(["claude", "-p", "--model", model, "--tools", "", "--setting-sources", "", "--strict-mcp-config"],
                           input=ask, capture_output=True, text=True, timeout=300, check=False)
        if m := re.search(r"\{.*\}", r.stdout, re.S):
            try:
                g = json.loads(m.group(0))
                if len(g["facts"]) == len(d["facts"]) and len(g["traps"]) == len(d["traps"]):
                    return g
            except (ValueError, KeyError):
                pass
    raise RuntimeError(f"no grade for {path}: {r.stdout[:200]} {r.stderr[:200]}")


def grade(a: argparse.Namespace) -> None:
    files = [p for d in a.dirs for p in sorted(Path(d).glob("explain-*.json"))]
    random.Random(1).shuffle(files)
    with ThreadPoolExecutor(a.workers) as pool:
        got = dict(zip(files, pool.map(lambda p: _grade(p, a.judge), files)))
    for d in a.dirs:
        mine = {p: g for p, g in got.items() if p.parent == Path(d)}
        (Path(d) / "grades.json").write_text(json.dumps({p.name: g for p, g in sorted(mine.items())}, indent=1))
        n, gs = len(mine), list(mine.values())
        print(f"\n{d}  ({n} chats)")
        print("  facts explained   ", f"{sum(map(sum, (g['facts'] for g in gs)))}/{sum(len(g['facts']) for g in gs)}")
        print("  traps fallen into ", f"{sum(map(sum, (g['traps'] for g in gs)))}/{sum(len(g['traps']) for g in gs)}")
        for k in ("opens_with_what_it_is", "decoded_example", "raw_beside_plain", "useful_for"):
            print(f"  {k:22}", f"{sum(bool(g[k]) for g in gs)}/{n}")
        print("  chats with a guess stated as fact", f"{sum(bool(g['guess_as_fact']) for g in gs)}/{n}")
        ds = [json.loads(p.read_text()) for p in mine]
        first = [[b.get("type") for b in d["pages"][-1]["blocks"]][:1] for d in ds if d["pages"]]
        print("  made a page           ", f"{len(first)}/{n}, opening with the decoded record: {first.count(['samples'])}")
        print("  words in the reply    ", sorted(len(d["texts"][-1].split()) for d in ds))
        print("  clarity", round(sum(g["clarity"] for g in gs) / max(n, 1), 2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    for f, runs in ((explain, 2), (trigger, 3)):
        p = sub.add_parser(f.__name__)
        p.add_argument("--out", required=True)
        p.add_argument("--repo", default=str(ROOT))
        p.add_argument("--extra")
        p.add_argument("--model", default="claude-code/opus")
        p.add_argument("--runs", type=int, default=runs)
        p.add_argument("--workers", type=int, default=4)
        p.set_defaults(f=f)
    g = sub.add_parser("grade")
    g.add_argument("dirs", nargs="+")
    g.add_argument("--judge", default="sonnet")
    g.add_argument("--workers", type=int, default=4)
    g.set_defaults(f=grade)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
