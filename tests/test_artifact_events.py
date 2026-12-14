"""A page saved or decided tells every open app at once (artifact.saved / artifact.decided on the project's event
stream), and a decision made on a version that has since changed is refused instead of landing on the new one."""

from __future__ import annotations

import pytest

from opentrain.app import artifacts as A
from opentrain.app.client import ClientError

TEXT = [{"type": "text", "text": "v2 fixed 3 tasks and broke 1."}]
ASK = {"question": "Ship v2?", "options": ["Ship it", "Keep v1"]}


def test_save_decide_and_delete_publish_events(tmp_path):
    seen: list[tuple[str, dict]] = []
    A.publish_to(tmp_path, lambda t, d: seen.append((t, d)))
    try:
        a = A.save(tmp_path, kind="release", title="Ship v2?", blocks=TEXT, decision=ASK, session_id="ses_1")
        A.save(tmp_path, kind="release", id=a["id"], title="Ship v2?", blocks=TEXT, decision=ASK, session_id="ses_1")
        A.decide(tmp_path, a["id"], "Ship it", version=2)
        A.delete_for_session(tmp_path, "ses_1")
    finally:
        A.publish_to(tmp_path, None)
    assert [t for t, _ in seen] == ["artifact.saved", "artifact.saved", "artifact.decided", "artifact.deleted"]
    assert seen[0][1] | {} == {"id": a["id"], "version": 1, "kind": "release", "session_id": "ses_1", "tab": "runs"}
    assert seen[1][1]["version"] == 2
    assert seen[2][1] == seen[1][1] | {"chosen": "Ship it"}
    # nothing wired: saving still works and sends nothing
    A.save(tmp_path, kind="note", title="Quiet", blocks=TEXT)
    assert len(seen) == 4


def test_a_broken_listener_never_breaks_a_save(tmp_path):
    def boom(t, d):
        raise RuntimeError("stream gone")

    A.publish_to(tmp_path, boom)
    try:
        assert A.save(tmp_path, kind="note", title="Still saved", blocks=TEXT)["version"] == 1
    finally:
        A.publish_to(tmp_path, None)


def test_decide_refuses_an_outdated_version(tmp_path):
    a = A.save(tmp_path, kind="release", title="Ship v2?", blocks=TEXT, decision=ASK)
    A.save(tmp_path, kind="release", id=a["id"], title="Ship v3?", blocks=TEXT, decision=ASK)
    with pytest.raises(A.StaleVersion) as exc:
        A.decide(tmp_path, a["id"], "Ship it", version=1)
    assert exc.value.current == 2 and exc.value.seen == 1 and "updated to v2" in str(exc.value)
    assert not A.get(tmp_path, a["id"])["decision"].get("chosen")  # nothing recorded on the new version
    assert A.decide(tmp_path, a["id"], "Ship it", version=2)["decision"]["chosen"] == "Ship it"


def test_the_server_streams_artifact_events_and_refuses_stale_decisions(live):
    project = live.hub.project(live.proj)
    client = live.client(live.proj)
    got: list[dict] = []
    off = project.store.subscribe(lambda e: got.append(e) if e["type"].startswith("artifact.") else None)
    try:
        sid = client.post("/api/session", {"title": "pages"})["id"]
        a = A.save(project.state, kind="release", title="Ship v2?", blocks=TEXT, decision=ASK, session_id=sid)
        A.save(project.state, kind="release", id=a["id"], title="Ship v3?", blocks=TEXT, decision=ASK, session_id=sid)

        with pytest.raises(ClientError) as exc:  # the app still showed v1
            client.post(f"/api/artifacts/{a['id']}/decide", {"option": "Ship it", "version": 1})
        assert exc.value.status == 409 and "updated to v2" in exc.value.message
        with pytest.raises(ClientError) as bad:
            client.post(f"/api/artifacts/{a['id']}/decide", {"option": "Ship it", "version": "2"})
        assert bad.value.status == 400

        done = client.post(f"/api/artifacts/{a['id']}/decide", {"option": "Ship it", "version": 2})
        assert done["decision"]["chosen"] == "Ship it" and done["version"] == 2
        # an older app that sends no version still decides on the latest
        b = A.save(project.state, kind="release", title="Ship v4?", blocks=TEXT, decision=ASK, session_id=sid)
        assert client.post(f"/api/artifacts/{b['id']}/decide", {"option": "Keep v1"})["decision"]["chosen"] == "Keep v1"
    finally:
        off()
    kinds = [(e["type"], e["data"]["id"], e["data"]["version"]) for e in got]
    assert kinds == [("artifact.saved", a["id"], 1), ("artifact.saved", a["id"], 2), ("artifact.decided", a["id"], 2),
                     ("artifact.saved", b["id"], 1), ("artifact.decided", b["id"], 1)]
    assert all(e["data"]["session_id"] == sid and e["durable"] is False for e in got)
    assert got[2]["data"]["chosen"] == "Ship it"
    assert all(e["location"] == str(live.proj.resolve()) for e in got)  # scoped to this project's tabs
