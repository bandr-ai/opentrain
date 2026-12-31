"""What the real Antigravity CLI does with a chat, against a stand-in Gemini API on localhost, in a home of its own: no
account, no spend, nothing of the user's read. Runs where ``agy`` is installed, or with OPENTRAIN_AGY=<its path>."""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from test_asking import _until
from test_message_during_command import _Chat

from opentrain.kernel import autonomy
from opentrain.kernel.engines import agents, antigravity

AGY = os.environ.get("OPENTRAIN_AGY") or shutil.which("agy")
pytestmark = pytest.mark.skipif(not AGY, reason="the Antigravity CLI is not installed (or set OPENTRAIN_AGY)")


def _newest(req):
    """What the model has not answered yet: after a resume, a notice of Antigravity's own follows the message."""
    said = req["contents"]
    last = max((i for i, c in enumerate(said) if c["role"] == "model"
                and not any("functionResponse" in p for p in c["parts"])), default=-1)
    return [p for c in said[last + 1:] for p in c["parts"]]


def _refused(schema, at):
    """What Google's own API answers 400 to in a tool's arguments (seen with a real login, agy 1.6.6)."""
    if str(schema.get("type")).lower() == "array" and "items" not in schema:
        return f"{at}.items: missing field."
    if "" in schema.get("enum", ()):
        return f"{at}.enum: cannot be empty"
    inner = [(k, v) for k, v in schema.get("properties", {}).items()] + [("items", schema.get("items") or {})]
    return next((r for k, v in inner if (r := v and _refused(v, f"{at}.{k}"))), None)


class _Gemini(BaseHTTPRequestHandler):
    """The Gemini API: the newest message's ``CALL:<tool>:<json>`` is called, ``SLOW`` answers half and waits, ``HTTP``
    is refused."""
    seen: list[dict] = []
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _json(self, code, body):
        raw = json.dumps(body).encode()
        self.send_response(code)
        for k, v in (("content-type", "application/json"), ("content-length", str(len(raw)))):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        self._json(200, {"models": []})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("content-length") or 0)) or b"{}")
        if "streamGenerateContent" not in self.path:
            return self._json(200, {"totalTokens": 1})
        self.seen.append(req)
        for t in req.get("tools", []):
            for f in t.get("functionDeclarations") or t.get("function_declarations") or []:
                if bad := _refused(f.get("parameters") or f.get("parametersJsonSchema") or {}, f["name"]):
                    return self._json(400, {"error": {"code": 400, "message": bad, "status": "INVALID_ARGUMENT"}})
        parts = _newest(req)
        text = "".join(p.get("text", "") for p in parts)
        call = re.search(r"CALL:(\w+):(\{.*\})", text)
        if "HTTP" in text:
            return self._json(400, {"error": {"code": 400, "message": "bad thing", "status": "INVALID_ARGUMENT"}})
        if any("functionResponse" in p for p in parts):
            out = [{"text": "I have "}, {"text": "it."}]
        elif call:
            out = [{"functionCall": {"name": f"mcp_opentrain_{call[1]}", "args": {**json.loads(call[2]), "toolSummary": "x"}}}]
        else:
            out = [{"text": "Hello "}, {"text": "there."}]
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("connection", "close")
        self.end_headers()
        self.close_connection = True
        for i, p in enumerate(out):
            if i and "SLOW" in json.dumps(parts):
                time.sleep(8)
            end = {"finishReason": "STOP"} if i == len(out) - 1 else {}
            row = {"candidates": [{"content": {"role": "model", "parts": [p]}, "index": 0, **end}], "modelVersion": "fake",
                   "usageMetadata": {"promptTokenCount": 1000, "cachedContentTokenCount": 400, "candidatesTokenCount": 20,
                                     "thoughtsTokenCount": 5, "totalTokenCount": 1025}}
            try:
                self.wfile.write(f"data: {json.dumps(row)}\r\n\r\n".encode())
                self.wfile.flush()
            except OSError:
                return


@pytest.fixture
def agy(live, monkeypatch, tmp_path):
    _Gemini.seen = []
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Gemini)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    home = tmp_path / "home"
    (home / ".gemini" / "antigravity-cli").mkdir(parents=True)
    (home / ".gemini" / "antigravity-cli" / "settings.json").write_text('{"modelProvider": "gemini"}')
    for k in list(os.environ):
        if k.startswith(("AGY", "GEMINI", "GOOGLE")):
            monkeypatch.delenv(k)
    for k, v in {"HOME": home, "GEMINI_API_KEY": "fake", "AGY_CLI_DISABLE_AUTO_UPDATE": "true",
                 "GOOGLE_GEMINI_BASE_URL": f"http://127.0.0.1:{srv.server_port}"}.items():
        monkeypatch.setenv(k, str(v))
    monkeypatch.setattr(antigravity, "agy_path", lambda: AGY)
    antigravity._login.clear()
    agents._live.clear()
    yield home
    srv.shutdown()
    antigravity._login.clear()
    agents._live.clear()


def _turn(chat, text):
    """Say it and wait for the turn; what the model was sent by its last call, and the turn's message."""
    n = len(_Gemini.seen)
    chat.say(text)
    chat.c.post(f"/api/session/{chat.sid}/wait", {"timeout": 40})
    assert len(_Gemini.seen) > n, chat.c.get(f"/api/session/{chat.sid}/message")[-1]
    return _Gemini.seen[-1], chat.c.get(f"/api/session/{chat.sid}/message")[-1]


def _said(req):
    return [p["text"] for c in req["contents"] if c["role"] == "user" for p in c["parts"] if "text" in p]


def _got(req):
    """What the newest call's result was to the model."""
    return next(p["functionResponse"]["response"] for p in _newest(req) if "functionResponse" in p)["output"]


def test_the_models_of_the_real_listing(agy):
    assert antigravity.signed_in() == "api key"
    rows = {m.id: m for m in antigravity.antigravity_models(AGY)}
    assert rows["gemini-4-neon"].efforts == ("low", "medium", "high", "xhigh")
    assert {"gemini-4-carbon", "gemini-4-hydrogen"} <= set(rows) and not [i for i in rows if i.endswith("-high")]


def test_a_chat_goes_on_across_turns_and_a_server_restart(live, agy):
    from harness import LiveServer

    chat = _Chat(live, "antigravity/gemini-4-neon")
    chat.c.patch(f"/api/session/{chat.sid}", {"effort": "low"})
    req, msg = _turn(chat, 'ALPHA CALL:shell:{"command": "echo built $((6*7))"}')
    assert chat.tool()["state"] == "completed" and "built 42" in chat.tool()["output"] and "built 42" in _got(req)
    assert "I have it." in chat.texts("assistant")[-1] and msg["finish"] == "stop" and msg["billing"] == "api"
    assert msg["tokens"] == {"input": 1200, "output": 50, "cache_read": 800, "requests": 2}
    assert req["generationConfig"]["thinkingConfig"]["thinkingLevel"].lower() == "low"
    system = "".join(p["text"] for p in req["systemInstruction"]["parts"])
    assert "You are OpenTrain" in system and antigravity.NOTE in system
    names = {f["name"] for t in req["tools"] for f in t["functionDeclarations"]}
    # all of them: past 20,000 tokens of definitions it leaves tools out, `run` first
    assert {f"mcp_opentrain_{t['name']}" for t in chat.c.get(f"/api/session/{chat.sid}/tools")} <= names
    assert {n for n in names if not n.startswith("mcp_opentrain_")} <= {"manage_task", "list_resources", "read_resource"}

    # another server, with another address and password: the conversation still starts its first MCP command
    chat.c.post(f"/api/session/{chat.sid}/autonomous", {"on": True, "minutes": 300})
    chat.c.post(f"/api/session/{chat.sid}/wait", {"timeout": 40})
    chat.c.post(f"/api/session/{chat.sid}/autonomous", {"on": False})
    live.stop()
    live.stop = lambda: None  # the fixture stops it too
    again = LiveServer(live.proj, password="another")
    try:
        chat.c = again.client(live.proj)
        req, msg = _turn(chat, 'BETA CALL:shell:{"command": "echo again $((7*7))"}')
        assert "again 49" in _got(req) and msg["tokens"]["input"] == 1200  # this turn's, not the conversation's
        said = _said(req)
        assert sum("ALPHA" in t for t in said) == 1 and any("The person gave this run 5 hours" in t for t in said)
        assert any(autonomy.OFF in t and "BETA" in t for t in said) and "You are OpenTrain" not in "".join(said)
        assert chat.c.get(f"/api/session/{chat.sid}")["context"]["used"] == 1000
    finally:
        again.stop()
    kept = b"".join(f.read_bytes() for f in agy.rglob("*") if f.is_file())
    assert b"ALPHA" in kept and b"OPENTRAIN_SERVER_PASSWORD" not in kept


@pytest.mark.parametrize("letter", ["x", "é", "中"])
def test_a_long_result_is_cut_by_opentrain_not_by_antigravity(live, agy, letter):
    chat = _Chat(live, "antigravity/default")
    command = f"python3 -c \"print('BEGIN'); [print('{letter}' * 60) for _ in range(400)]; print('END')\""
    got = _got(_turn(chat, f"CALL:shell:{json.dumps({'command': command})}")[0])
    assert "BEGIN" in got and "END" in got and "truncated" not in got and ".gemini" not in got
    saved = Path(re.search(r"saved, exactly, at (\S+) \(", got)[1])
    assert saved.read_text().count(letter * 60) == 400


def test_a_long_message_keeps_its_end(live, agy):
    chat = _Chat(live, "antigravity/default")
    req, _ = _turn(chat, "START " + "é" * 120_000 + " FINISH")
    said = _said(req)[-1]
    assert "START" in said and "FINISH" in said and "[Now:" in said and "<truncated" not in said
    assert "FINISH" in Path(re.search(r"saved, exactly, at (\S+) \(", said)[1]).read_text()


def test_a_chat_antigravity_no_longer_has_starts_again(live, agy):
    chat = _Chat(live, "antigravity/default")
    _turn(chat, "ALPHA")
    for d in ("brain", "conversations"):
        shutil.rmtree(agy / ".gemini" / "antigravity-cli" / d)
    n = len(_Gemini.seen)
    chat.say("BETA")
    chat.c.post(f"/api/session/{chat.sid}/wait", {"timeout": 40})
    assert "not found" in chat.c.get(f"/api/session/{chat.sid}/message")[-1]["error"] and len(_Gemini.seen) == n
    said = _said(_turn(chat, "GAMMA")[0])[-1]
    assert all(w in said for w in ("ALPHA", "BETA", "GAMMA"))


def test_tools_it_has_no_room_for_are_named_and_opentrains_stay(live, agy):
    from opentrain.kernel.tool import Tool, schema

    live.hub.project(live.proj).services["tools"].add(*(
        Tool(f"theirs__{i}", "d" * size, schema(), lambda ctx: "ok", group="mcp") for i, size in enumerate((900, 20_000))))
    req, _ = _turn(_Chat(live, "antigravity/default"), "hi")
    names = {f["name"] for t in req["tools"] for f in t["functionDeclarations"]}
    assert {"mcp_opentrain_run", "mcp_opentrain_theirs__0"} <= names and "mcp_opentrain_theirs__1" not in names
    assert "cannot call them in this chat (another engine can): theirs__1." in req["systemInstruction"]["parts"][0]["text"]


@pytest.mark.parametrize("how", [True, "force", "stop"])
def test_a_message_of_a_cut_turn_is_there_once(live, agy, how):
    chat = _Chat(live, "antigravity/default")
    chat.say("ALPHA SLOW")
    _until(lambda: "Hello" in "".join(chat.texts("assistant")) or _Gemini.seen, 30)
    time.sleep(0.5)
    if how == "stop":
        chat.stop()
    chat.say("BETA", interrupt=None if how == "stop" else how)
    _until(lambda: "BETA" in "".join(_said(_Gemini.seen[-1])), 30)
    assert "".join(_said(_Gemini.seen[-1])).count("ALPHA") == 1


@pytest.mark.parametrize("how", [True, "stop"])
def test_a_message_told_with_a_calls_result_is_there_once(live, agy, how):
    chat = _Chat(live, "antigravity/default")
    chat.say('CALL:shell:{"command": "sleep 6; echo built 42"}')
    _until(lambda: chat.tool() and chat.tool()["state"] == "running", 30)
    chat.say("ALPHA SLOW", interrupt=True)
    _until(lambda: "ALPHA" in json.dumps(_Gemini.seen[-1]["contents"]), 30)
    time.sleep(0.5)
    if how == "stop":
        chat.stop()
    chat.say("BETA", interrupt=None if how == "stop" else how)
    _until(lambda: "BETA" in json.dumps(_Gemini.seen[-1]["contents"]), 30)
    assert json.dumps(_Gemini.seen[-1]["contents"]).count("ALPHA") == 1


def test_a_refused_model_call_says_why(live, agy):
    chat = _Chat(live, "antigravity/default")
    _, msg = _turn(chat, "HTTP")
    assert msg["finish"] == "error" and "bad thing" in msg["error"]
