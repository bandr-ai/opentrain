"""A remembered Modal server that is gone from the account in use is neither called nor silently deployed
again: someone stopped it, so it comes back only when asked (serving_start)."""

from __future__ import annotations

import json

from opentrain.recipes.backends import modal_backend as mb


def test_a_server_gone_from_this_account_comes_back_only_when_asked(tmp_path, monkeypatch):
    import pytest

    state = tmp_path / "modal.json"
    state.write_text(json.dumps({"Qwen/Q": {"url": "https://old-workspace--opentrain-serve-qwen-q.modal.run", "adapters": {}}}))
    monkeypatch.setenv("OPENTRAIN_MODAL_STATE", str(state))
    monkeypatch.setattr(mb, "fit_gpus", lambda base, gpus, chosen: gpus)  # "Qwen/Q" has no size; not what this tests
    monkeypatch.setattr(mb, "serving_key", lambda: "k")
    deployed = []
    monkeypatch.setattr(mb, "deploy", lambda base, adapters=None, gpu=None: deployed.append(base) or "https://new--opentrain-serve-qwen-q.modal.run")
    mb._live.clear()
    monkeypatch.setattr(mb, "_live_url", lambda base: None)  # not deployed in the account in use
    with pytest.raises(mb.ServerStopped, match="no longer deployed"):
        mb.endpoint("Qwen/Q")
    assert deployed == []
    ep = mb.serving_start("Qwen/Q")
    assert deployed == ["Qwen/Q"] and ep.base_url == "https://new--opentrain-serve-qwen-q.modal.run/v1"


def test_a_server_still_there_is_reused(tmp_path, monkeypatch):
    url = "https://ws--opentrain-serve-qwen-q.modal.run"
    state = tmp_path / "modal.json"
    sig = mb.serve_signature("Qwen/Q", mb.serve_gpu("Qwen/Q"))  # built from the settings in force now
    state.write_text(json.dumps({"Qwen/Q": {"url": url, "adapters": {}, "runtime_adapters": True, "signature": sig,
                                           "gpu": mb.serve_gpu("Qwen/Q")}}))
    monkeypatch.setenv("OPENTRAIN_MODAL_STATE", str(state))
    monkeypatch.setattr(mb, "serving_key", lambda: "k")
    monkeypatch.setattr(mb, "deploy", lambda *a, **k: (_ for _ in ()).throw(AssertionError("redeployed")))
    for live in (url, "unknown"):  # there, or Modal could not be asked: the remembered one is tried
        monkeypatch.setattr(mb, "_live_url", lambda base, live=live: live)
        assert mb.endpoint("Qwen/Q").base_url == url + "/v1"
