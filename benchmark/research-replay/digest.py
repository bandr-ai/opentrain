"""Write a replay task's digest.txt: every tool call and reply of the main agent and the recipe agent, in order,
with seconds since each session's first call. Reads the sessions from the task's own server.

usage: python3 -I digest.py <task folder>   (the folder run.py made: port, pw and run.jsonl in it)
"""
import base64
import json
import sys
import urllib.request
from pathlib import Path


def get(port: str, pw: str, path: str):
    auth = "Basic " + base64.b64encode(f"opentrain:{pw}".encode()).decode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers={"Authorization": auth})
    return json.load(urllib.request.urlopen(req, timeout=30))


def sessions(run_jsonl: Path) -> list[str]:
    """The chat's session and every subagent session its tool calls started, in the order they appear."""
    out: list[str] = []
    for line in run_jsonl.read_text().splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        data = e.get("data")
        tool = data.get("tool") if isinstance(data, dict) else None
        meta = (tool.get("metadata") if isinstance(tool, dict) else None) or {}
        for sid in (e.get("aggregate"), meta.get("session_id")):
            if sid and sid.startswith("ses_") and sid not in out:
                out.append(sid)
    return out


def lines(messages: list[dict]) -> list[str]:
    out, t0 = [], None
    for m in messages:
        for p in m.get("parts", []):
            if p["type"] == "tool":
                t = p["tool"]
                start = (t.get("time") or {}).get("start") or 0
                t0 = t0 or start
                args = json.dumps(t.get("input"))[:500]
                result = (t.get("output") or t.get("error") or "")[:300]
                out.append(f"[{start - t0:5.0f}s] {t.get('name')} {args} -> {result!r}")
            elif p["type"] == "text" and m.get("role") == "assistant":
                out.append("TEXT " + p.get("text", "").replace("\n", " | "))
    return out


def main(d: Path) -> None:
    port, pw = (d / "port").read_text().strip(), (d / "pw").read_text().strip()
    out = []
    for sid in sessions(d / "run.jsonl"):
        try:
            messages = get(port, pw, f"/api/session/{sid}/message")
        except Exception as exc:  # noqa: BLE001 - one session that does not answer still leaves the others
            out.append(f"===== {sid}: {exc}")
            continue
        (d / f"{sid}.json").write_text(json.dumps(messages))
        out += [f"===== {sid}", *lines(messages)]
    (d / "digest.txt").write_text("\n".join(out) + "\n")
    print(d.name, len(out), "lines")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
