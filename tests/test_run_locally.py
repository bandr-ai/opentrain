"""Running a trained version on this machine: the LoRA merge (``serve/merge_lora.py``), the formats built from it
and the local servers (``serve/local.py``), the CLI, and ``opentrain gpus`` seeing what they start."""

from __future__ import annotations

import json
import os
import runpy
import sys
import types
from pathlib import Path

import pytest

from opentrain.evals.registry import Registry
from opentrain.kernel.state import ensure
from opentrain.serve import local

MERGE = Path(local.__file__).with_name("merge_lora.py")


# ------------------------------------------------------------------------------------------------ the merge


def _merge(tmp_path, cfg, adapter_tensors, base_tensors, shard="model.safetensors", index=False, config=None,
           before=None):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    ad, base, out = tmp_path / "ad", tmp_path / "base", tmp_path / "out"
    ad.mkdir()
    base.mkdir()
    (ad / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", **cfg}))
    save_file(adapter_tensors, str(ad / "adapter_model.safetensors"))
    save_file(base_tensors, str(base / shard))
    if index:
        (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: shard for k in base_tensors}}))
    (base / "config.json").write_text(json.dumps(config or {}))
    (base / "tokenizer_config.json").write_text('{"from": "base"}')
    (ad / "tokenizer_config.json").write_text('{"from": "adapter"}')
    if before:
        before(base, ad)
    old = sys.argv
    sys.argv = ["merge_lora.py", str(ad), str(base), str(out)]
    try:
        runpy.run_path(str(MERGE), run_name="__main__")
    finally:
        sys.argv = old
    from safetensors.torch import load_file

    return torch, load_file(str(out / shard)), out


def test_merge_adds_the_scaled_lora_product_and_keeps_the_trained_tokenizer(tmp_path, capsys):
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(0)
    w, a, b = (torch.randn(6, 4, generator=g), torch.randn(2, 4, generator=g), torch.randn(6, 2, generator=g))
    other = torch.randn(3, 3, generator=g)
    torch, got, out = _merge(
        tmp_path, {"r": 2, "lora_alpha": 8},
        {"base_model.model.model.layers.0.q_proj.lora_A.weight": a,
         "base_model.model.model.layers.0.q_proj.lora_B.weight": b},
        {"model.layers.0.q_proj.weight": w, "model.norm.weight": other})
    assert torch.allclose(got["model.layers.0.q_proj.weight"], w + 4.0 * (b @ a), atol=1e-5)  # alpha / r = 4
    assert torch.equal(got["model.norm.weight"], other)
    assert json.loads((out / "tokenizer_config.json").read_text()) == {"from": "adapter"}  # training's renderer
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["merged"] == 1


def test_merge_handles_rslora_embeddings_patterns_and_saved_modules(tmp_path):
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(1)
    emb, ea, eb = torch.randn(10, 4, generator=g), torch.randn(4, 10, generator=g), torch.randn(4, 4, generator=g)
    v, va, vb = torch.randn(4, 4, generator=g), torch.randn(4, 4, generator=g), torch.randn(4, 4, generator=g)
    head = torch.randn(10, 4, generator=g)
    torch, got, _ = _merge(
        tmp_path, {"r": 4, "lora_alpha": 8, "use_rslora": True, "alpha_pattern": {"v_proj": 16}},
        {"base_model.model.model.embed_tokens.lora_embedding_A": ea,
         "base_model.model.model.embed_tokens.lora_embedding_B": eb,
         "base_model.model.model.layers.0.v_proj.lora_A.weight": va,
         "base_model.model.model.layers.0.v_proj.lora_B.weight": vb,
         "base_model.model.lm_head.modules_to_save.default.weight": head},
        {"model.embed_tokens.weight": emb, "model.layers.0.v_proj.weight": v, "lm_head.weight": torch.zeros(10, 4)},
        index=True)
    assert torch.allclose(got["model.embed_tokens.weight"], emb + 4.0 * (eb @ ea).T, atol=1e-5)  # 8 / sqrt(4)
    assert torch.allclose(got["model.layers.0.v_proj.weight"], v + 8.0 * (vb @ va), atol=1e-5)  # 16 / sqrt(4)
    assert torch.equal(got["lm_head.weight"], head)


def test_merge_finds_the_text_model_inside_a_vision_language_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    w, a, b = torch.ones(2, 2), torch.ones(1, 2), torch.ones(2, 1)
    torch, got, _ = _merge(
        tmp_path, {"r": 1, "lora_alpha": 1},
        {"base_model.model.model.layers.0.o_proj.lora_A.weight": a,
         "base_model.model.model.layers.0.o_proj.lora_B.weight": b},
        {"model.language_model.layers.0.o_proj.weight": w, "mtp.layers.0.o_proj.weight": w.clone()})
    assert torch.equal(got["model.language_model.layers.0.o_proj.weight"], w + 1)
    assert torch.equal(got["mtp.layers.0.o_proj.weight"], w)  # another top module: not this adapter's


def test_merge_refuses_dora_with_the_reason(tmp_path, capsys):
    torch = pytest.importorskip("torch")
    with pytest.raises(SystemExit):
        _merge(tmp_path, {"r": 1, "lora_alpha": 1, "use_dora": True},
               {"base_model.model.x.lora_A.weight": torch.ones(1, 2)}, {"x.weight": torch.ones(2, 2)})
    assert "DoRA" in json.loads(capsys.readouterr().out.strip().splitlines()[-1])["error"]


# -------------------------------------------------------------------------------- formats and runtimes


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    d = ensure(tmp_path / "proj")
    reg = Registry(d)
    reg.add(run_id=None, base_model="Qwen/Qwen3.5-4B", backend="modal", checkpoint="modal://job-1",
            serving={"lora_rank": 16})
    reg.add_prompt("v1", "be brief", base_model="Qwen/Qwen3.5-4B")
    return d


@pytest.fixture
def steps(monkeypatch, project):
    """Every step recorded instead of run; each makes what it would have made."""
    seen: list[list[str]] = []

    def fake_export(state, version, out):
        dest = Path(out) / version
        dest.mkdir(parents=True)
        (dest / "adapter_config.json").write_text('{"r": 16}')
        (dest / "adapter_model.safetensors").write_bytes(b"x")
        return {"folder": str(dest)}

    def fake_run(cmd, what, log):
        seen.append(cmd)
        if "merge_lora.py" in " ".join(cmd):
            Path(cmd[-1]).mkdir(parents=True)
            return json.dumps({"merged": 3, "replaced": 0, "shards": 1}) + "\n"
        if "--mlx-path" in cmd:
            Path(cmd[cmd.index("--mlx-path") + 1]).mkdir(parents=True)
        if "--outfile" in cmd:
            Path(cmd[cmd.index("--outfile") + 1]).write_bytes(b"GGUF")
        return ""

    import opentrain.data.export as export_mod

    monkeypatch.setattr(export_mod, "export_weights", fake_export)
    monkeypatch.setattr(local, "_run", fake_run)
    monkeypatch.setattr(local, "_uv", lambda deps: ["uv", "run", *[f"--with={d}" for d in deps]])
    monkeypatch.setattr(local, "llama_cpp_source", lambda: Path("/llama"))
    return seen


def test_each_format_is_built_once_from_the_one_before(project, steps):
    res = local.export(project, "v1", "gguf")
    assert res["path"].endswith("models/local/v1/v1-q8_0.gguf") and res["format"] == "gguf"
    merge, conv = steps
    assert merge[-3:-1] == [str(local.folder(project, "v1") / "adapter"), "Qwen/Qwen3.5-4B"]
    assert conv[conv.index("--outtype") + 1] == "q8_0" and "--with=transformers>=5" in conv
    local.export(project, "v1", "mlx", quant="4")
    assert len(steps) == 3 and steps[-1][-2:] == ["--q-bits", "4"]  # the merge is not done again
    local.export(project, "v1", "gguf")
    assert len(steps) == 3  # nor the GGUF


def test_a_prompt_version_has_no_weights_to_run(project, steps):
    with pytest.raises(local.LocalError, match="prompt version"):
        local.export(project, "v2", "merged")


def test_mlx_server_gets_the_thinking_setting_and_is_recorded(project, steps, monkeypatch):
    started = {}

    class Proc:
        pid = 4242

        def poll(self):
            return None

    def popen(cmd, **kw):
        started["cmd"] = cmd
        return Proc()

    monkeypatch.setattr(local.subprocess, "Popen", popen)
    monkeypatch.setattr(local, "_wait", lambda *a, **k: None)
    monkeypatch.setattr(local, "_port_busy", lambda port: False)
    rec = local.run(project, "v1", "mlx", port=9001)
    cmd = started["cmd"]
    assert "mlx_lm.server" in cmd and cmd[cmd.index("--port") + 1] == "9001"
    assert json.loads(cmd[cmd.index("--chat-template-args") + 1]) == {"enable_thinking": False}
    assert rec["base_url"] == "http://127.0.0.1:9001/v1" and rec["pid"] == 4242
    assert Registry(project).get("v1").serving["local"]["runtime"] == "mlx"
    assert Registry(project).get("v1").serving["lora_rank"] == 16  # the rest of serving is kept

    killed = []
    monkeypatch.setattr(local.os, "killpg", lambda pid, sig: None)  # alive
    monkeypatch.setattr(local, "_ours", lambda pid, path: pid == 4242 and path.endswith("mlx"))
    monkeypatch.setattr(local, "_kill_group", lambda pid: killed.append(pid) or True)
    assert local.stop(project, "v1") and killed == [4242]
    assert "local" not in Registry(project).get("v1").serving


def test_ollama_k_quants_are_made_by_ollama_from_a_bf16_file(project, steps, monkeypatch):
    monkeypatch.setattr(local.shutil, "which", lambda name: "/usr/bin/ollama" if name == "ollama" else "/usr/bin/uv")
    monkeypatch.setattr(local, "_wait", lambda *a, **k: None)
    rec = local.run(project, "v1", "ollama", quant="q4_K_M")
    conv, create = steps[-2], steps[-1]
    assert conv[conv.index("--outtype") + 1] == "bf16"
    assert create[:3] == ["ollama", "create", "opentrain-v1"] and create[-2:] == ["--quantize", "q4_K_M"]
    assert rec["base_url"] == "http://127.0.0.1:11434/v1" and "pid" not in rec
    assert rec["model"] == "opentrain-v1:latest" and "think" in rec["note"]  # Ollama's own switch, said
    assert (local.folder(project, "v1") / "Modelfile").read_text().startswith("FROM ")


def test_the_default_runtime_follows_the_machine(monkeypatch):
    monkeypatch.setattr(local.sys, "platform", "darwin")
    monkeypatch.setattr(local.platform, "machine", lambda: "arm64")
    assert local.default_runtime() == "mlx"
    monkeypatch.setattr(local.sys, "platform", "linux")
    monkeypatch.setattr(local.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(local.shutil, "which", lambda name: "/x/ollama" if name == "ollama" else None)
    assert local.default_runtime() == "ollama"
    monkeypatch.setattr(local.shutil, "which", lambda name: None)
    with pytest.raises(local.LocalError, match="export <version> --as gguf"):
        local.default_runtime()


def test_the_cli_exports_and_says_how_to_load_it(project, steps, capsys):
    from opentrain.app.commands import model

    assert model.main(["export", "v1", "--as", "gguf", "--state", str(project)]) == 0
    out = capsys.readouterr().out
    assert "v1-q8_0.gguf" in out and "ollama create opentrain-v1" in out
    assert model.main(["export", "v9", "--state", str(project)]) == 1


def test_opentrain_gpus_lists_the_local_servers_it_started():
    from opentrain.serve import gpus

    items = gpus._local_items([(10, "/bin/uv run mlx_lm.server --model /p/.opentrain/models/local/v1/mlx"),
                               (11, "python mlx_lm.server --model /p/.opentrain/models/local/v1/mlx --port 8400"),
                               (12, "/usr/bin/llama-server -m /p/models/local/v1/v1-q8_0.gguf --jinja"),
                               (13, "mlx_lm.server --model some/other/model"),
                               (14, "vllm serve Qwen/Q --lora-modules coder=/p/models/local/v1/adapter")])
    assert [i.id for i in items] == ["pid:11", "pid:12", "pid:14"]  # the uv launcher is not a second server


def test_start_local_server_runs_a_locally_trained_version_through_serve_local(project, monkeypatch):
    from opentrain.serve import serving

    reg = Registry(project)
    v = reg.add(run_id=None, base_model="Qwen/Qwen3.5-4B", backend="local", checkpoint="/tmp/ad")
    def fake_run(state, version, port):
        rec = {"base_url": f"http://127.0.0.1:{port}/v1", "model": "m", "pid": os.getpid()}  # a live process
        reg.update(version, serving={"local": rec})
        return rec

    monkeypatch.setattr(local, "run", fake_run)
    ep, pid = serving.start_local_server(v, project, port=8411)
    assert (ep.base_url, ep.model, pid) == ("http://127.0.0.1:8411/v1", "m", os.getpid())
    ep2 = serving.endpoint_for(reg.get(v.version))  # every other caller reads the same record
    assert (ep2.base_url, ep2.model) == ("http://127.0.0.1:8411/v1", "m")
    with pytest.raises(serving.ServingError, match="model run v1"):
        serving.start_local_server(types.SimpleNamespace(backend="modal", version="v1"), project)


# ------------------------------------------------------------------------------------- review fixes (Codex)


def test_a_retrained_checkpoint_rebuilds_every_format(project, steps):
    local.export(project, "v1", "gguf")
    assert len(steps) == 2
    Registry(project).update("v1", checkpoint="modal://job-2")
    local.export(project, "v1", "gguf")
    assert len(steps) == 4  # merged again from the new adapter, then converted again


def test_export_never_replaces_what_is_at_the_destination(project, steps, tmp_path):
    (tmp_path / "out" / "v1-q8_0.gguf").mkdir(parents=True)
    (tmp_path / "out" / "v1-q8_0.gguf" / "keep.txt").write_text("mine")
    with pytest.raises(local.LocalError, match="already exists"):
        local.export(project, "v1", "gguf", out=tmp_path / "out")
    assert (tmp_path / "out" / "v1-q8_0.gguf" / "keep.txt").read_text() == "mine"
    res = local.export(project, "v1", "merged", out=tmp_path / "out")
    assert res["path"] == str((tmp_path / "out" / "v1-merged").resolve())
    same = local.export(project, "v1", "gguf", out=local.folder(project, "v1"))  # the cache's own folder
    assert Path(same["path"]).is_file()


def test_bad_quant_values_are_refused_before_any_work(project, steps):
    with pytest.raises(local.LocalError, match="2, 3, 4, 5, 6 or 8 bits"):
        local.export(project, "v1", "mlx", quant="q4_K_M")
    with pytest.raises(local.LocalError, match="Ollama"):
        local.export(project, "v1", "gguf", quant="q4_K_M")
    assert len(steps) == 0


def test_a_busy_port_is_refused_and_a_failed_start_kills_its_group(project, steps, monkeypatch):
    monkeypatch.setattr(local, "_port_busy", lambda port: True)
    with pytest.raises(local.LocalError, match="port 8400 is in use"):
        local.run(project, "v1", "mlx")

    class Proc:
        pid = 99

        def poll(self):
            return None

    killed = []
    monkeypatch.setattr(local, "_port_busy", lambda port: False)
    monkeypatch.setattr(local.subprocess, "Popen", lambda cmd, **kw: Proc())
    monkeypatch.setattr(local, "_kill_group", lambda pid: killed.append(pid))

    def interrupted(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(local, "_wait", interrupted)
    with pytest.raises(KeyboardInterrupt):
        local.run(project, "v1", "mlx")
    assert killed == [99] and "local" not in Registry(project).get("v1").serving


def test_wait_wants_its_own_model_not_whatever_answers(monkeypatch, tmp_path):
    monkeypatch.setattr(local, "_answers", lambda url: ["other-model"])
    with pytest.raises(local.LocalError, match="not 'mine'"):
        local._wait("http://127.0.0.1:1/v1", "mine", None, tmp_path / "log", timeout=2)


def test_local_vllm_is_served_with_the_versions_thinking_setting(project, steps, monkeypatch):
    Registry(project).update("v1", serving={"lora_rank": 16, "thinking": True})
    started = {}

    class Proc:
        pid = 5

        def poll(self):
            return None

    monkeypatch.setattr(local.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(local, "_port_busy", lambda port: False)
    monkeypatch.setattr(local, "_wait", lambda *a, **k: None)
    monkeypatch.setattr(local.subprocess, "Popen", lambda cmd, **kw: started.update(cmd=cmd) or Proc())
    local.run(project, "v1", "vllm")
    cmd = started["cmd"]
    assert json.loads(cmd[cmd.index("--default-chat-template-kwargs") + 1]) == {"enable_thinking": True}


def test_merge_reads_peft_saved_embedding_base_layers_and_unties_a_tied_head(tmp_path):
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(2)
    emb = torch.randn(10, 4, generator=g)
    ea, eb = torch.randn(2, 10, generator=g), torch.randn(4, 2, generator=g)
    base_dir = tmp_path / "pre"
    base_dir.mkdir()
    torch, got, out = _merge(
        tmp_path, {"r": 2, "lora_alpha": 2},
        {"base_model.model.model.embed_tokens.base_layer.weight": emb.clone(),
         "base_model.model.model.embed_tokens.lora_embedding_A": ea,
         "base_model.model.model.embed_tokens.lora_embedding_B": eb},
        {"model.embed_tokens.weight": emb}, index=True, config={"tie_word_embeddings": True})
    assert torch.allclose(got["model.embed_tokens.weight"], emb + (eb @ ea).T, atol=1e-5)
    assert torch.equal(got["lm_head.weight"], emb)  # the output head keeps the weights it had
    assert json.loads((out / "config.json").read_text())["tie_word_embeddings"] is False
    assert "lm_head.weight" in json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]


def test_merge_never_drops_a_layer_index_to_find_a_tensor(tmp_path, capsys):
    torch = pytest.importorskip("torch")
    with pytest.raises(SystemExit):
        _merge(tmp_path, {"r": 1, "lora_alpha": 1},
               {"base_model.model.model.layers.12.q_proj.lora_A.weight": torch.ones(1, 2),
                "base_model.model.model.layers.12.q_proj.lora_B.weight": torch.ones(2, 1)},
               {"model.layers.0.q_proj.weight": torch.ones(2, 2)})
    assert "no tensor" in json.loads(capsys.readouterr().out.strip().splitlines()[-1])["error"]


def test_merge_zero_alpha_is_a_zero_update_and_patterns_are_grouped_like_peft(tmp_path):
    torch = pytest.importorskip("torch")
    w = torch.ones(2, 2)
    torch, got, _ = _merge(
        tmp_path, {"r": 1, "lora_alpha": 0, "alpha_pattern": {"q_proj|v_proj": 2}},
        {"base_model.model.model.layers.0.k_proj.lora_A.weight": torch.ones(1, 2),
         "base_model.model.model.layers.0.k_proj.lora_B.weight": torch.ones(2, 1),
         "base_model.model.model.layers.0.v_proj.lora_A.weight": torch.ones(1, 2),
         "base_model.model.model.layers.0.v_proj.lora_B.weight": torch.ones(2, 1)},
        {"model.layers.0.k_proj.weight": w.clone(), "model.layers.0.v_proj.weight": w.clone()})
    assert torch.equal(got["model.layers.0.k_proj.weight"], w)  # alpha 0
    assert torch.equal(got["model.layers.0.v_proj.weight"], w + 2)  # matched by the second alternative


def test_the_trained_template_replaces_the_bases_template_file(tmp_path):
    pytest.importorskip("torch")
    import torch as t

    def extra(base, ad):
        (base / "chat_template.jinja").write_text("BASE")
        (ad / "tokenizer_config.json").write_text('{"chat_template": "TRAINED"}')

    torch, _, out = _merge(tmp_path, {"r": 1, "lora_alpha": 1}, {"base_model.model.x.lora_A.weight": t.ones(1, 2),
                                                                 "base_model.model.x.lora_B.weight": t.ones(2, 1)},
                           {"x.weight": t.ones(2, 2)}, before=extra)
    assert not (out / "chat_template.jinja").exists()
    assert json.loads((out / "tokenizer_config.json").read_text())["chat_template"] == "TRAINED"


def test_stop_keeps_the_record_of_a_server_it_cannot_confirm(project, monkeypatch):
    Registry(project).update("v1", serving={"local": {"pid": 77, "path": "/w/mlx", "runtime": "mlx",
                                                       "base_url": "http://127.0.0.1:8400/v1", "model": "/w/mlx"}})
    monkeypatch.setattr(local.os, "killpg", lambda pid, sig: None)
    monkeypatch.setattr(local, "_ours", lambda pid, path: False)
    with pytest.raises(local.LocalError, match="record is kept"):
        local.stop(project, "v1")
    assert Registry(project).get("v1").serving["local"]["pid"] == 77


def test_a_run_that_fails_early_leaves_the_running_server_up(project, steps, monkeypatch):
    Registry(project).update("v1", serving={"local": {"pid": 77, "path": "/w/mlx", "runtime": "mlx",
                                                       "base_url": "u", "model": "m"}})
    stopped = []
    monkeypatch.setattr(local, "stop", lambda state, version: stopped.append(version))
    with pytest.raises(local.LocalError):
        local.run(project, "v1", "mlx", quant="9")
    with pytest.raises(local.LocalError, match="does not apply"):
        local.run(project, "v1", "vllm", quant="4")
    monkeypatch.setattr(local.shutil, "which", lambda name: "/usr/bin/" + name)
    with pytest.raises(local.LocalError, match="Ollama quantizes to"):
        local.run(project, "v1", "ollama", quant="q4_K_X")
    assert stopped == [] and len(steps) == 0


def test_an_ollama_name_with_a_tag_is_awaited_as_given(project, steps, monkeypatch):
    monkeypatch.setattr(local.shutil, "which", lambda name: "/usr/bin/" + name)
    seen = {}
    monkeypatch.setattr(local, "_wait", lambda url, model, *a, **k: seen.update(model=model))
    local.run(project, "v1", "ollama", name="coder:q8")
    assert seen["model"] == "coder:q8"


def test_merge_never_takes_another_tower_for_the_one_the_adapter_names(tmp_path, capsys):
    torch = pytest.importorskip("torch")
    with pytest.raises(SystemExit):
        _merge(tmp_path, {"r": 1, "lora_alpha": 1},
               {"base_model.model.model.language_model.layers.0.q_proj.lora_A.weight": torch.ones(1, 2),
                "base_model.model.model.language_model.layers.0.q_proj.lora_B.weight": torch.ones(2, 1)},
               {"model.vision_model.layers.0.q_proj.weight": torch.ones(2, 2)})
    assert "no tensor" in json.loads(capsys.readouterr().out.strip().splitlines()[-1])["error"]


def test_a_trained_jinja_template_drops_the_one_inside_the_bases_tokenizer_config(tmp_path):
    pytest.importorskip("torch")
    import torch as t

    def extra(base, ad):
        (base / "tokenizer_config.json").write_text('{"chat_template": "BASE", "eos_token": "<e>"}')
        (ad / "tokenizer_config.json").unlink()
        (ad / "chat_template.jinja").write_text("TRAINED")

    _, _, out = _merge(tmp_path, {"r": 1, "lora_alpha": 1}, {"base_model.model.x.lora_A.weight": t.ones(1, 2),
                                                             "base_model.model.x.lora_B.weight": t.ones(2, 1)},
                       {"x.weight": t.ones(2, 2)}, before=extra)
    assert (out / "chat_template.jinja").read_text() == "TRAINED"
    assert json.loads((out / "tokenizer_config.json").read_text()) == {"eos_token": "<e>"}


def test_gpus_listing_survives_a_process_with_no_command():
    from opentrain.serve import gpus

    assert gpus._local_items([(5, "")]) == []


def test_stopping_a_listed_server_stops_the_uv_group_it_runs_in():
    """`gpus --stop` lists the server uv started, which is in uv's group, not leading its own: the whole group goes."""
    import os
    import subprocess
    import time

    from opentrain.recipes.backends import pid_alive
    from opentrain.serve import gpus

    launcher = subprocess.Popen(["sh", "-c", "sleep 60 & wait"], start_new_session=True)
    for _ in range(50):
        kids = subprocess.run(["pgrep", "-P", str(launcher.pid)], capture_output=True, text=True).stdout.split()
        if kids:
            break
        time.sleep(0.1)
    server = int(kids[0])
    assert os.getpgid(server) == launcher.pid != server
    ok, _ = gpus.kill_group(server, grace=5)
    launcher.wait(timeout=10)
    assert ok and not pid_alive(server) and launcher.returncode is not None


def test_running_a_version_again_replaces_its_own_server_on_the_same_port(project, steps, monkeypatch):
    reg = Registry(project)
    v = reg.get("v1")
    reg.update("v1", serving={**(v.serving or {}), "local": {"base_url": "http://127.0.0.1:8400/v1", "pid": 77,
                                                            "runtime": "mlx", "path": "/x/mlx", "model": "m"}})
    order = []
    monkeypatch.setattr(local, "_port_busy", lambda port: not any(o == "stopped" for o in order))
    monkeypatch.setattr(local, "stop", lambda state, version: order.append("stopped") or True)

    class Proc:
        pid = 88

        def poll(self):
            return None

    monkeypatch.setattr(local.subprocess, "Popen", lambda cmd, **kw: order.append("started") or Proc())
    monkeypatch.setattr(local, "_wait", lambda *a, **k: None)
    rec = local.run(project, "v1", "mlx")
    assert order == ["stopped", "started"] and rec["pid"] == 88
    reg.update("v1", serving={**(reg.get("v1").serving or {}), "local": {"base_url": "http://127.0.0.1:9000/v1"}})
    order.clear()
    with pytest.raises(local.LocalError, match="port 8400 is in use"):  # another server on the port: refused
        local.run(project, "v1", "mlx")


def test_a_failed_build_leaves_no_staging_folder(project, steps, monkeypatch):
    def broken(cmd, what, log):
        if "merge_lora.py" in " ".join(cmd):
            Path(cmd[-1]).mkdir(parents=True)
            (Path(cmd[-1]) / "model.safetensors").write_bytes(b"x" * 1000)
            raise local.LocalError("merge failed")
        return ""

    monkeypatch.setattr(local, "_run", broken)
    with pytest.raises(local.LocalError, match="merge failed"):
        local.merged(project, "v1")
    assert not list(local.folder(project, "v1").glob("*.partial-*"))


def test_a_record_whose_server_is_gone_is_not_an_endpoint(project, monkeypatch):
    from opentrain.recipes import backends
    from opentrain.serve import serving

    reg = Registry(project)
    v = reg.add(run_id=None, base_model="Qwen/Qwen3.5-0.8B", backend="local", checkpoint=str(project / "ad"),
                serving={"local": {"base_url": "http://127.0.0.1:8400/v1", "model": "m", "pid": 123}})
    monkeypatch.setattr(backends, "pid_alive", lambda pid: True)
    assert serving._endpoint_for(reg.get(v.version)).base_url == "http://127.0.0.1:8400/v1"
    monkeypatch.setattr(backends, "pid_alive", lambda pid: False)
    assert serving._endpoint_for(reg.get(v.version)).model != "m"  # the record is not used
