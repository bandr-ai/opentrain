"""Images the person attaches to a chat: kept in the project, named on the message, opened by ``read``, and handed
to an engine as a picture."""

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


def test_only_real_images_are_kept_and_only_ones_this_project_attached_are_named(tmp_path):
    class P:
        state = tmp_path / "state"

    assert images.sniff(PNG) == "image/png" and images.sniff(b"\xff\xd8\xff\xe0") == "image/jpeg"
    assert images.sniff(b"RIFF\0\0\0\0WEBPVP8 ") == "image/webp" and images.sniff(b'{"a": 1}') is None
    with pytest.raises(ValueError, match="only PNG"):
        images.save(P, b"not an image")
    with pytest.raises(ValueError, match="5 MB"):
        images.save(P, PNG + b"\0" * images.MAX_BYTES)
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
        c.post("/api/attachment", {"data": base64.b64encode(b"hello").decode()})
    with pytest.raises(ClientError):
        c.post(f"/api/session/{s['id']}/prompt", {"text": "look", "images": ["/etc/hosts"]})

    c.post(f"/api/session/{s['id']}/prompt", {"text": "what is wrong here?", "images": [up["path"]]})
    store = live.hub.project(live.proj).store
    item = _until(lambda: (store.find("inbox", session_id=s["id"]) or [None])[0])
    assert f"[Image attached: {up['path']}]" in item["text"] and "`read`" in item["text"]
    assert item["said"] == "what is wrong here?" and item["files"] == [up["path"]]

    # an image alone, with no words, is a message too
    c.post(f"/api/session/{s['id']}/prompt", {"text": "", "images": [up["path"]]})
    _until(lambda: len(store.find("inbox", session_id=s["id"])) == 2)
