"""What the real Claude Code and Codex keep of a turn that is cut, against a model API on localhost that takes a while
to its first token. No account and no spend. Opt-in, as it needs the CLIs: OPENTRAIN_LIVE_CLIS=1.

A message must be in the model's history exactly once, whenever the next one lands: sent as a prompt, handed over as the
answer of a running call, or a command's result."""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from test_asking import _until
from test_message_during_command import _apart, _Chat

pytestmark = pytest.mark.skipif(os.environ.get("OPENTRAIN_LIVE_CLIS") != "1",
                                reason="real CLIs, fake model API: set OPENTRAIN_LIVE_CLIS=1")
FIRST_TOKEN = 3.0
RESULT = "has ended. Its result"


class _Api(BaseHTTPRequestHandler):
    """Anthropic's Messages and OpenAI's Responses. "go" gets a shell call; the first request with ``slow`` in it and
    without BETA waits ``FIRST_TOKEN``."""
    seen: list[str] = []
    slow, shell = "", None

    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(404)
        self.send_header("content-length", "0")
        self.end_headers()

    do_HEAD = do_GET

    def ev(self, t, **k):
        self.wfile.write(f"event: {t}\ndata: {json.dumps({'type': t, **k})}\n\n".encode())
        self.wfile.flush()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("content-length") or 0)) or b"{}")
        said = json.dumps(body.get("messages") or body.get("input") or "")
        turn = bool(body.get("tools")) and "count_tokens" not in self.path
        if turn:
            self.seen.append(said)
        self.send_response(200)
        self.send_header("content-type", "text/event-stream" if body.get("stream") else "application/json")
        self.end_headers()
        call = turn and self.shell and "built 42" not in said
        try:
            if not body.get("stream"):
                self.wfile.write(json.dumps({"id": "m", "type": "message", "role": "assistant", "model": "x",
                                             "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
                                             "usage": {"input_tokens": 1, "output_tokens": 1}}).encode())
                return
            if turn and self.slow in said and "BETA" not in said:
                time.sleep(FIRST_TOKEN)
            (self.claude if "messages" in body else self.codex)(call)
        except OSError:
            pass

    def claude(self, call):
        n = {"input_tokens": 1, "output_tokens": 1}
        self.ev("message_start", message={"id": f"m{len(self.seen)}", "type": "message", "role": "assistant", "model": "x",
                                          "content": [], "stop_reason": None, "stop_sequence": None, "usage": n})
        block, delta = ({"type": "tool_use", "id": "t1", "name": "mcp__opentrain__shell", "input": {}},
                        {"type": "input_json_delta", "partial_json": json.dumps({"command": self.shell})}) if call else \
            ({"type": "text", "text": ""}, {"type": "text_delta", "text": "fine"})
        self.ev("content_block_start", index=0, content_block=block)
        self.ev("content_block_delta", index=0, delta=delta)
        if not call:
            time.sleep(0.6)
        self.ev("content_block_stop", index=0)
        self.ev("message_delta", delta={"stop_reason": "tool_use" if call else "end_turn", "stop_sequence": None}, usage=n)
        self.ev("message_stop")

    def codex(self, call):
        self.ev("response.created", response={"id": "r"})
        self.ev("response.output_item.done", output_index=0, item={
            "type": "function_call", "id": "f1", "call_id": "c1", "name": "shell", "namespace": "mcp__opentrain",
            "arguments": json.dumps({"command": self.shell})} if call else {
            "type": "message", "id": "m1", "role": "assistant", "content": [{"type": "output_text", "text": "fine"}]})
        if not call:
            time.sleep(0.6)
        self.ev("response.completed", response={"id": "r", "usage": {
            "input_tokens": 1, "output_tokens": 1, "total_tokens": 2, "input_tokens_details": None,
            "output_tokens_details": None}})


@pytest.fixture(params=["claude-code/default", "codex/gpt-5"])
def chat(live, monkeypatch, tmp_path, request):
    from opentrain.kernel.engines.codex import CodexProvider

    if not shutil.which(request.param.split("-")[0].split("/")[0]):
        pytest.skip("not installed")
    _Api.seen, _Api.slow, _Api.shell = [], "ALPHA", None
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Api)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}"
    for k in list(os.environ):
        if k.startswith(("CLAUDE", "ANTHROPIC")):
            monkeypatch.delenv(k)
    for k, v in {"ANTHROPIC_BASE_URL": url, "ANTHROPIC_API_KEY": "sk-ant-fake", "CLAUDE_CONFIG_DIR": tmp_path / "home",
                 "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "CODEX_HOME": tmp_path / "home", "FAKE_KEY": "x"}.items():
        monkeypatch.setenv(k, str(v))
    (tmp_path / "home").mkdir()
    (tmp_path / "home" / "auth.json").write_text('{"auth_mode": "apikey", "OPENAI_API_KEY": "sk-fake"}')
    real = CodexProvider.argv

    def argv(self, *a, **k):
        v = real(self, *a, **k)
        i = v.index("--json") + 1
        return [*v[:i], "-c", f'model_providers.fake={{name="fake",base_url="{url}/v1",env_key="FAKE_KEY",'
                              'wire_api="responses",supports_websockets=false}', "-c", 'model_provider="fake"', *v[i:]]

    monkeypatch.setattr(CodexProvider, "argv", argv)
    yield _Chat(live, request.param)
    srv.shutdown()


def _next(chat, how):
    """BETA, sent ``how``; returns the model's history when it reads it."""
    if how == "stop":
        chat.stop()
    chat.say("BETA", interrupt=None if how == "stop" else how)
    _until(lambda: "BETA" in _Api.seen[-1], 30)
    return _Api.seen[-1]


HOW = pytest.mark.parametrize("how", [True, "force", "stop"])


@HOW
@pytest.mark.parametrize("gap", [0, 0.05, 0.5, 1.5, FIRST_TOKEN + 0.02])
def test_a_prompt(chat, gap, how):
    chat.say("go")
    _until(lambda: _Api.seen and chat.status() == "idle", 30)
    chat.say("ALPHA start")
    _until(lambda: "ALPHA" in _Api.seen[-1], 30)
    time.sleep(gap)
    assert _next(chat, how).count("ALPHA start") == 1


@HOW
@pytest.mark.parametrize("gap", [0, 0.05, 0.5])
def test_a_message_heard_as_the_answer_of_a_running_call(chat, gap, how):
    _Api.shell = "sleep 8; echo built 42"
    chat.say("go")
    _until(lambda: chat.tool() and chat.tool()["state"] == "running", 30)
    time.sleep(0.5)
    chat.say('ALPHA start "one"\nrun', interrupt=True)
    _until(lambda: "ALPHA" in _Api.seen[-1], 30)
    time.sleep(gap)
    assert _next(chat, how).count("ALPHA start") == 1


@HOW
@pytest.mark.parametrize("slow", [RESULT, "no such text"])
@pytest.mark.parametrize("gap", [0, 0.05, 0.1, 0.5])
def test_a_commands_result(chat, gap, slow, how):
    _Api.shell, _Api.slow = "sleep 3; echo built 42", slow
    chat.say("go")
    _until(lambda: chat.tool() and chat.tool()["state"] == "running", 30)
    time.sleep(0.5)
    chat.say("hm", interrupt=True)
    _until(lambda: RESULT in _Api.seen[-1], 30)
    time.sleep(gap)
    assert _next(chat, how).count(RESULT) == 1


@HOW
@pytest.mark.parametrize("gap", [0.5, 1.5])
def test_a_message_heard_before_a_reminder(chat, gap, how):
    """The call ends, OpenTrain reminds the agent to carry on (the same turn, a new CLI run), and that run is cut."""
    chat.sid = chat.c.post("/api/session", {
        "model": chat.c.get(f"/api/session/{chat.sid}")["model"], "agent": "train",
        "metadata": {"autonomous": True, "auto_minutes": 60, "auto_until": time.time() + 3600}})["id"]
    _Api.shell = "sleep 2; echo built 42"
    chat.say("go")
    _until(lambda: chat.tool() and chat.tool()["state"] == "running", 30)
    time.sleep(0.5)
    chat.say("ALPHA start", interrupt=True)
    _until(lambda: "ALPHA" in _Api.seen[-1], 30)
    n = len(_Api.seen)
    _until(lambda: len(_Api.seen) > n, 30)
    time.sleep(gap)
    said = _next(chat, how)
    chat.stop()
    assert said.count("ALPHA start") == 1


@pytest.mark.parametrize("gap", [0, 0.02, 0.05, 0.1])
@pytest.mark.parametrize("first", ["stop", "force"])
def test_a_message_right_after_a_stop(chat, tmp_path, first, gap):
    done = tmp_path / "done"
    _Api.shell = f"sleep 5; touch {done}; echo built 42"
    chat.say("go")
    _until(lambda: chat.tool() and chat.tool()["state"] == "running", 30)
    time.sleep(0.5)
    stop = threading.Thread(target=chat.stop if first == "stop" else lambda: chat.say("X", interrupt="force"))
    stop.start()
    time.sleep(gap)
    chat.say("BETA", interrupt=True)
    stop.join()
    time.sleep(5)
    assert not done.exists()
    # at 0 the server may take BETA first, and the Stop then stops it: it goes out with the next message
    chat.say("GAMMA")
    _until(lambda: "GAMMA" in _Api.seen[-1], 30)
    assert _Api.seen[-1].count("BETA") == 1


@pytest.mark.parametrize("first", [True, "force"])
@pytest.mark.parametrize("second", [None, True])
def test_messages_right_after_a_stop_keep_their_order(chat, first, second):
    _Api.shell = "sleep 8; echo built 42"
    chat.say("go")
    _until(lambda: chat.tool() and chat.tool()["state"] == "running", 30)
    time.sleep(0.5)
    _apart(chat.stop, lambda: chat.say("ONE", interrupt=first), lambda: chat.say("TWO", interrupt=second), by=0.008)
    _until(lambda: "ONE" in _Api.seen[-1] and "TWO" in _Api.seen[-1], 30)
    assert chat.texts("user") == ["go", "ONE", "TWO"]
    assert _Api.seen[-1].index("ONE") < _Api.seen[-1].index("TWO")
