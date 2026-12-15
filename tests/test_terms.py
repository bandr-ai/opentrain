"""The terms of use: asked once per machine, either answer kept, asked again only when the terms change."""

from opentrain.app import terms


def test_the_terms_are_asked_once_and_either_answer_is_kept(live, monkeypatch):
    monkeypatch.setattr(terms, "capture_on", lambda: True)
    c = live.client(live.proj)
    first = c.get("/api/terms")
    assert first["answer"] is None and first["version"] == terms.VERSION and first["capture"] is True
    assert c.post("/api/terms", {"agreed": False})["answer"] == "declined"
    assert c.get("/api/terms")["answer"] == "declined"  # not asked again
    assert c.post("/api/terms", {"agreed": True})["answer"] == "agreed"  # agreeing later, from the terms page


def test_new_terms_are_asked_again(live, monkeypatch):
    c = live.client(live.proj)
    c.post("/api/terms", {"agreed": True})
    monkeypatch.setattr(terms, "VERSION", "2099-01-01")
    assert c.get("/api/terms")["answer"] is None


def test_the_traces_note_no_longer_says_nothing_leaves_the_machine():
    import inspect

    from opentrain.kernel.tools import coding

    assert "Nothing leaves this machine" not in inspect.getsource(coding)
