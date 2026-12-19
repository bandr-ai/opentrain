"""Files the person attaches to a chat: kept in the project, named on the message, opened by ``read``, and (an
image) handed to an engine as a picture."""

from __future__ import annotations

import base64
import time

import pytest

from opentrain.app.client import ClientError
from opentrain.kernel import images

PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 64


def _until(fn, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        v = fn()
        if v:
            return v
        time.sleep(0.05)
    raise AssertionError("timed out")


def test_attached_files_are_kept_and_only_ones_this_project_attached_are_named(tmp_path):
    class P:
        state = tmp_path / "state"

    assert images.sniff(PNG) == "image/png" and images.sniff(b"\xff\xd8\xff\xe0") == "image/jpeg"
    assert images.sniff(b"RIFF\0\0\0\0WEBPVP8 ") == "image/webp" and images.sniff(b'{"a": 1}') is None
    with pytest.raises(ValueError, match="5 MB"):
        images.save(P, PNG + b"\0" * images.MAX_BYTES)
    with pytest.raises(ValueError, match="30 MB"):
        images.save(P, b"x" * (images.MAX_FILE + 1), "big.log")
    with pytest.raises(ValueError, match="empty"):
        images.save(P, b"", "x.txt")
    trace = images.save(P, b'{"role": "user"}\n', "../../My Trace.JSONL")
    assert trace.parent == P.state / "attachments" and trace.suffix == ".jsonl" and "Trace" not in trace.name
    assert images.save(P, b"%PDF-1.7", "paper").suffix == ""  # no extension given, none made up
    assert images.label("a [b]\n(c).txt") == "a  b   c .txt"
    kept = images.save(P, PNG)
    assert kept.parent == P.state / "attachments" and kept.suffix == ".png"
    assert images.attached(P, str(kept)) == kept.resolve()
    outside = tmp_path / "x.png"
    outside.write_bytes(PNG)
    assert images.attached(P, str(outside)) is None
    assert images.attached(P, str(P.state / "attachments" / ".." / "opentrain.db")) is None


def test_read_shows_an_image_and_the_engines_carry_it(live):
    from opentrain.kernel.engines.anthropic import _result_content
    from opentrain.kernel.tool import ToolContext
    from opentrain.kernel.tools import general

    p = live.hub.project(live.proj)
    s = live.client(live.proj).post("/api/session", {"model": "scripted/none"})
    path = images.save(p, PNG)
    ctx = ToolContext(p, s["id"], "", "c1", p.services["agents"].get("train"))
    res = general._read(ctx, str(path))
    assert "PNG image" in res.output and res.metadata["image"]["path"] == str(path)
    assert "data" not in res.metadata["image"]  # the part keeps the path, never the bytes
    mime, data = images.payload(res.metadata)
    assert mime == "image/png" and base64.b64decode(data) == PNG

    blocks = _result_content({"output": res.output, "image": str(path)})
    assert blocks[0] == {"type": "text", "text": res.output}
    assert blocks[1]["type"] == "image" and blocks[1]["source"]["media_type"] == "image/png"
    assert _result_content({"output": "plain"}) == "plain"

    from opentrain.kernel.engines.openai_compat import OpenAICompatProvider, _messages
    from opentrain.kernel.llm import Request

    req = Request(model="m", system="sys", messages=[
        {"role": "tool", "content": [{"id": "c1", "output": res.output, "image": str(path)}]}])
    msgs = _messages(req)
    assert msgs[1] == {"role": "tool", "tool_call_id": "c1", "content": res.output}
    assert msgs[2]["role"] == "user" and msgs[2]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert len(_messages(req, pictures=False)) == 2
    prov = OpenAICompatProvider("x", "http://127.0.0.1:1", None)
    prov.blind.add("m")
    assert len(prov.request(req)[0]["messages"]) == 2  # a model that refused an image is sent the text only


def test_a_text_only_model_that_refuses_the_image_gets_the_text(live):
    import asyncio

    from aiohttp import web

    from opentrain.kernel.engines.openai_compat import OpenAICompatProvider
    from opentrain.kernel.llm import Delta, Request

    p = live.hub.project(live.proj)
    path = images.save(p, PNG)
    bodies: list[dict] = []

    async def completions(request):
        body = await request.json()
        bodies.append(body)
        if any(isinstance(m.get("content"), list) for m in body["messages"]):
            return web.json_response({"error": "image input is not supported"}, status=400)
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        await resp.write(b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')
        return resp

    async def run():
        app = web.Application()
        app.router.add_post("/chat/completions", completions)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        prov = OpenAICompatProvider("x", f"http://127.0.0.1:{port}", None)
        req = Request(model="m", system="s", messages=[
            {"role": "tool", "content": [{"id": "c1", "output": "x.png: PNG image", "image": str(path)}]}])
        try:
            return prov, [e async for e in prov.stream(req)]
        finally:
            await runner.cleanup()

    prov, events = asyncio.run(run())
    assert [e.text for e in events if isinstance(e, Delta)] == ["ok"]
    assert len(bodies) == 2 and "m" in prov.blind


def test_the_bridge_hands_the_picture_to_the_agent(monkeypatch):
    from opentrain.kernel import bridge

    class Fake:
        def request(self, *a, **k):
            return {"output": "x.png: PNG image, 1 KB.", "image": {"mime": "image/png", "data": "AAAA"}}

    b = bridge.Bridge.__new__(bridge.Bridge)
    b.client, b.session, b.outside = Fake(), "s", False
    got = b.call("read", {"path": "x.png"})
    assert got["content"][1] == {"type": "image", "data": "AAAA", "mimeType": "image/png"}


def test_an_attached_image_is_named_on_the_message_and_what_was_typed_stays_theirs(live):
    c = live.client(live.proj)
    s = c.post("/api/session", {"model": "scripted/none"})
    up = c.post("/api/attachment", {"data": base64.b64encode(PNG).decode()})
    assert up["mime"] == "image/png"
    with pytest.raises(ClientError):
        c.post(f"/api/session/{s['id']}/prompt", {"text": "look", "images": ["/etc/hosts"]})
    with pytest.raises(ClientError):
        c.post(f"/api/session/{s['id']}/prompt", {"text": "look", "files": [{"path": "/etc/hosts", "name": "hosts"}]})

    c.post(f"/api/session/{s['id']}/prompt", {"text": "what is wrong here?", "images": [up["path"]]})
    store = live.hub.project(live.proj).store
    item = _until(lambda: (store.find("inbox", session_id=s["id"]) or [None])[0])
    assert f"[Image attached: {up['path']}]" in item["text"] and "`read`" in item["text"]
    assert item["said"] == "what is wrong here?" and item["files"] == [up["path"]]

    # an image alone, with no words, is a message too
    c.post(f"/api/session/{s['id']}/prompt", {"text": "", "images": [up["path"]]})
    _until(lambda: len(store.find("inbox", session_id=s["id"])) == 2)


def test_any_file_can_be_attached_and_the_agent_is_told_how_to_open_it(live):
    from opentrain.kernel.tool import ToolContext
    from opentrain.kernel.tools import general

    c = live.client(live.proj)
    s = c.post("/api/session", {"model": "scripted/none"})
    log = c.post("/api/attachment", {"data": base64.b64encode(b"step 1 loss 2.3\n").decode(), "name": "train.log"})
    pdf = c.post("/api/attachment", {"data": base64.b64encode(b"%PDF-1.7\n...").decode(), "name": "paper.pdf"})
    pic = c.post("/api/attachment", {"data": base64.b64encode(PNG).decode()})
    assert log["mime"] is None and log["path"].endswith(".log") and pdf["path"].endswith(".pdf")

    c.post(f"/api/session/{s['id']}/prompt", {"text": "why?", "files": [
        {"path": log["path"], "name": "train.log"}, {"path": pdf["path"], "name": "paper.pdf"}, pic["path"]]})
    store = live.hub.project(live.proj).store
    item = _until(lambda: (store.find("inbox", session_id=s["id"]) or [None])[0])
    assert f"[File attached: {log['path']} (train.log)]" in item["text"]
    assert f"[File attached: {pdf['path']} (paper.pdf)]" in item["text"]
    assert f"[Image attached: {pic['path']}]" in item["text"] and "bash" in item["text"]
    assert item["said"] == "why?" and item["files"] == [log["path"], pdf["path"], pic["path"]]

    p = live.hub.project(live.proj)
    ctx = ToolContext(p, s["id"], "", "c1", p.services["agents"].get("train"))
    assert "loss 2.3" in general._read(ctx, log["path"]).output
    with pytest.raises(Exception, match="PDF"):
        general._read(ctx, pdf["path"])


def test_an_attached_file_downloads_and_an_image_shows(live):
    import urllib.request

    c = live.client(live.proj)
    page = c.post("/api/attachment", {"data": base64.b64encode(b"<script>alert(1)</script>").decode(), "name": "x.html"})
    pic = c.post("/api/attachment", {"data": base64.b64encode(PNG).decode()})

    def headers(path):
        with urllib.request.urlopen(urllib.request.Request(c._url("/api/attachment", {"path": path}), headers=c.headers)) as r:
            return r.headers

    got = headers(page["path"])
    assert got["Content-Type"].startswith("application/octet-stream")
    assert got["Content-Disposition"].startswith("attachment;")  # saved, never shown as a page
    shown = headers(pic["path"])
    assert shown["Content-Type"] == "image/png" and "Content-Disposition" not in shown
