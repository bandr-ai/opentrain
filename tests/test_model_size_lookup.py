"""A model is sized from what the Hub says about it, looked up the first time anything sizes it (a teacher, a
judge, a base model), never from its name alone; a server's GPUs are checked against that size before it starts."""

from __future__ import annotations

import pytest

from opentrain.recipes import hardware, models
from opentrain.recipes.backends import modal_backend as mb


def _hub_answers(monkeypatch, model_id: str, by_dtype: dict[str, int], layers=48, kv_heads=2, head_dim=256):
    """A Hub that knows one model: its safetensors parameter counts by dtype and its config; counts the calls."""
    calls: list[str] = []

    def hub(url, timeout=15):
        calls.append(url)
        if model_id not in url:
            raise OSError("not this model")
        if url.endswith("config.json"):
            return {"architectures": ["X"], "num_hidden_layers": layers, "num_key_value_heads": kv_heads,
                    "head_dim": head_dim, "num_attention_heads": 16, "max_position_embeddings": 32768}
        return {"id": model_id, "safetensors": {"total": sum(by_dtype.values()), "parameters": by_dtype},
                "pipeline_tag": "text-generation", "config": {}}

    monkeypatch.setattr(models, "_fetch", hub)
    monkeypatch.setattr(models, "template_text", lambda *a, **k: None)
    return calls


def test_a_model_with_no_size_in_its_name_is_sized_from_the_hub_the_first_time_it_is_sized(monkeypatch):
    # 180B in FP8: 1 byte a parameter as served. Its name says nothing of its size.
    calls = _hub_answers(monkeypatch, "acme/flash-next-fp8", {"F8_E4M3": 180_000_000_000, "BF16": 2_700_000_000})
    m = hardware.model_memory("acme/flash-next-fp8")
    assert m["assumed"] == [] and m["params_b"] == pytest.approx(182.7) and m["weights_gb"] == pytest.approx(185.4)
    fit = mb.serve_fit("acme/flash-next-fp8")
    assert fit["count"] == 2 and "B200" not in fit["gpus"]  # one B200 (180 GB) cannot hold it
    n = len(calls)
    hardware.model_memory("acme/flash-next-fp8")
    assert len(calls) == n  # cached after the first look


def test_the_hub_is_asked_once_for_a_model_it_cannot_answer_for_and_the_reason_is_kept(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(models, "_fetch", lambda url, timeout=15: calls.append(url) or (_ for _ in ()).throw(OSError("down")))
    a = hardware.model_memory("acme/unsized")
    b = hardware.model_memory("acme/unsized")
    assert a["assumed"] == ["size unknown, assumed 8B"] and "down" in a["unknown_because"] and b == a
    assert len(calls) == 1


def test_nothing_is_looked_up_inside_no_hub(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(models, "_fetch", lambda url, timeout=15: calls.append(url) or {})
    with models.no_hub():
        assert hardware.model_memory("probe/model-27B")["params_b"] == 27  # from its name, the probe's purpose
    assert calls == []


def test_a_chosen_gpu_that_cannot_hold_the_model_is_refused_before_the_server_starts(monkeypatch):
    _hub_answers(monkeypatch, "acme/flash-next-fp8", {"F8_E4M3": 180_000_000_000})
    with pytest.raises(mb.ModalError, match=r"H200 cannot hold acme/flash-next-fp8.*H200:2"):
        mb.fit_gpus("acme/flash-next-fp8", ["H200"], chosen=True)
    said: list[str] = []
    monkeypatch.setattr("opentrain.kernel.progress.say", said.append)
    assert mb.fit_gpus("acme/flash-next-fp8", ["H100:2", "H200:2"], chosen=True) == ["H200:2"]
    assert "left out H100:2" in said[0]


def test_a_model_of_unknown_size_serves_where_it_is_told_and_asks_where_when_not(monkeypatch):
    with pytest.raises(mb.ModalError, match="size is unknown.*give the GPU"):
        mb.fit_gpus("acme/unsized", mb.serve_gpu("acme/unsized"), chosen=False)
    monkeypatch.setattr("opentrain.kernel.progress.say", lambda line: None)
    assert mb.fit_gpus("acme/unsized", ["H200"], chosen=True) == ["H200"]


def test_a_modal_teacher_is_priced_on_the_gpu_it_is_given_and_sized_from_the_hub_when_not(monkeypatch):
    from opentrain.data import teacher as teach_mod

    _hub_answers(monkeypatch, "acme/flash-next-fp8", {"F8_E4M3": 180_000_000_000})
    monkeypatch.setattr("opentrain.kernel.progress.say", lambda line: None)
    who = teach_mod.parse("modal:acme/flash-next-fp8")
    assert teach_mod.estimate(who, 10)["gpu"].endswith(":2")
    assert teach_mod.estimate(who, 10, gpu="B200:2")["gpu"] == "B200:2"
    with pytest.raises(mb.ModalError, match="cannot hold"):
        teach_mod.estimate(who, 10, gpu="H100")


def test_every_serving_path_takes_checked_gpus_from_serve_gpu(monkeypatch):
    # a server, a batched eval or sample, and their prices all come through serve_gpu: none guesses a size
    with pytest.raises(mb.ModalError, match="size is unknown"):
        mb.serve_gpu("acme/unsized")  # the default a caller computes and passes on
    with pytest.raises(mb.ModalError, match="size is unknown"):
        mb.eval_gpus("acme/unsized", 100, 512)
    _hub_answers(monkeypatch, "acme/flash-next-fp8", {"F8_E4M3": 180_000_000_000})
    with pytest.raises(mb.ModalError, match="cannot hold"):
        mb.eval_gpus("acme/flash-next-fp8", gpus=["H100", "H200"])  # the sampling route checks a choice too
    monkeypatch.setattr("opentrain.kernel.progress.say", lambda line: None)
    assert mb.eval_gpus("acme/flash-next-fp8", gpus=["H200", "H200:2"]) == ["H200:2"]


def test_a_checkpoint_with_no_safetensors_counts_is_sized_from_its_weight_files(monkeypatch):
    def hub(url, timeout=15):
        if url.endswith("config.json"):
            return {"architectures": ["X"], "torch_dtype": "float32", "num_hidden_layers": 24}
        if url.endswith("?blobs=true"):
            return {"siblings": [{"rfilename": "pytorch_model.bin", "size": 4_000_000_000},
                                 {"rfilename": "tf_model.h5", "size": 4_000_000_000},  # the same weights again
                                 {"rfilename": "training_args.bin", "size": 5_000}]}
        return {"id": "acme/old-bin", "pipeline_tag": "text-generation", "config": {}}

    monkeypatch.setattr(models, "_fetch", hub)
    monkeypatch.setattr(models, "template_text", lambda *a, **k: None)
    m = hardware.model_memory("acme/old-bin")
    assert m["assumed"] == [] and m["params_b"] == pytest.approx(1.0) and m["weights_gb"] == pytest.approx(2.0)


def test_the_refusal_says_why_the_size_is_unknown(monkeypatch):
    monkeypatch.setattr(models, "_fetch", lambda url, timeout=15: (_ for _ in ()).throw(OSError("timed out")))
    with pytest.raises(mb.ModalError, match="could not ask Hugging Face"):
        mb.serve_gpu("acme/unsized")


def test_a_batched_eval_is_sized_for_the_context_it_loads_not_the_servers_setting(monkeypatch):
    # 60 GB of weights; 1 MB of KV a token: 8k of context fits one H100, 64k does not
    _hub_answers(monkeypatch, "acme/long", {"BF16": 30_000_000_000}, layers=64, kv_heads=16, head_dim=256)
    monkeypatch.setattr(models, "serve_context", lambda base: 65536)
    from opentrain.kernel import settings

    real = settings.get
    monkeypatch.setattr(settings, "get", lambda k, *a: 8192 if k == "serve_max_model_len" else real(k, *a))
    assert mb.serve_gpu("acme/long", ["H100"]) == ["H100"]  # the server, at its 8k setting
    with pytest.raises(mb.ModalError, match="cannot hold"):
        mb.eval_gpus("acme/long", gpus=["H100"])  # the batch loads 64k


def test_a_deployed_servers_gpus_are_its_default_whatever_its_size(monkeypatch, tmp_path):
    import json

    state = tmp_path / "modal.json"
    state.write_text(json.dumps({"acme/unsized": {"url": "https://x", "gpu": ["H200"]}}))
    monkeypatch.setenv("OPENTRAIN_MODAL_STATE", str(state))
    assert mb.serve_gpu("acme/unsized") == ["H200"]  # prices and listings of a running server never fail
