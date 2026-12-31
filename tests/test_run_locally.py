"""Running a trained version on this machine: the LoRA merge (``serve/merge_lora.py``), the formats built from it
and the local servers (``serve/local.py``), the CLI, and ``opentrain gpus`` seeing what they start."""

from __future__ import annotations

import contextlib
import enum
import json
import os
import runpy
import signal
import subprocess
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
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


_HEAD = json.dumps({"model.layers.0.w": {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]}}).encode()
WEIGHTS = len(_HEAD).to_bytes(8, "little") + _HEAD + b"ab"
"""A safetensors file with one two-byte tensor."""


def _whole(project, tmp_path, monkeypatch, where):
    """A job's folder with a merged model and nothing else, as an agent's own training script saves it."""
    from types import SimpleNamespace

    from opentrain.data import export
    from opentrain.evals import registry

    files = {"config.json": b'{"model_type": "llama"}', "model.safetensors": WEIGHTS, "tokenizer.json": b"{}",
             "extra/notes.txt": b"n", "checkpoints/100/model.safetensors": b"a save"}
    if where == "volume":
        at = {f"jobs/8da4/merged/{k}": v for k, v in files.items()}
        kinds = enum.IntEnum("FileEntryType", {"FILE": 1, "DIRECTORY": 2})  # Modal's: its str() is "2", not a name
        listed = [SimpleNamespace(path=p, type=kinds.FILE) for p in at]
        listed.append(SimpleNamespace(path="jobs/8da4/merged/extra", type=kinds.DIRECTORY))  # reading it raises
        monkeypatch.setattr(registry, "_volume_file", at.get)
        monkeypatch.setattr(registry, "_volume_files", lambda folder: {
            k: len(v) for k, v in files.items() if "/" not in k})
        monkeypatch.setattr(export, "_modal_volume", lambda: SimpleNamespace(
            listdir=lambda prefix, recursive: listed, read_file=lambda p: iter([at[p]])))
        source = "/vol/jobs/8da4/merged"
    else:
        for k, v in files.items():
            (tmp_path / "job/merged" / k).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / "job/merged" / k).write_bytes(v)
        source = str(tmp_path / "job/merged")
    return Registry(project).add_outside(registry.resolve_outside(source, "Qwen/Qwen3.5-4B")).version


@pytest.mark.parametrize("where", ["volume", "folder"])
def test_a_job_folder_with_only_a_merged_model_is_exported_and_run_as_it_is(project, tmp_path, monkeypatch, where):
    """A model an agent's own script had merged and saved could be neither registered nor exported: every step took a
    version to be an adapter. It was converted by hand."""
    ran = []

    def fake_run(cmd, what, log):
        ran.append(cmd)
        Path(cmd[cmd.index("--mlx-path") + 1]).mkdir(parents=True)
        return ""

    monkeypatch.setattr(local, "_run", fake_run)
    monkeypatch.setattr(local, "_uv", lambda deps: ["uv", "run"])
    v = _whole(project, tmp_path, monkeypatch, where)
    local.export(project, v, "mlx")
    (convert,) = ran  # no merge
    src = Path(convert[convert.index("--hf-path") + 1])
    assert (src / "model.safetensors").read_bytes() == WEIGHTS
    if where == "folder":
        assert src == (tmp_path / "job/merged").resolve()  # used where it is
    out = Path(local.export(project, v, "merged", out=tmp_path / "out")["path"])
    assert (out / "tokenizer.json").is_file() and (out / "extra/notes.txt").is_file() and not (out / "checkpoints").exists()
    with pytest.raises(local.LocalError, match="whole model, with no adapter"):
        local.export(project, v, "adapter")

    started = []
    monkeypatch.setattr(local.shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(local.subprocess, "Popen", lambda cmd, **kw: started.append(cmd) or types.SimpleNamespace(pid=1))
    monkeypatch.setattr(local, "_wait", lambda *a, **k: None)
    monkeypatch.setattr(local, "_port_busy", lambda port: False)
    local.run(project, v, "vllm", port=9001)
    assert started[0][:3] == ["vllm", "serve", str(src)] and "--enable-lora" not in started[0]
    assert started[0][started[0].index("--served-model-name") + 1] == f"opentrain-{v}"


def test_a_whole_model_on_the_volume_is_never_scored_as_an_adapter(project, tmp_path, monkeypatch):
    from opentrain.app import delivery
    from opentrain.kernel.complete import batch_target
    from opentrain.serve.serving import ServingError, endpoint_for

    v = Registry(project).get(_whole(project, tmp_path, monkeypatch, "volume"))
    assert batch_target(v.version, project) is None
    with pytest.raises(ServingError, match="whole model on the opentrain Modal volume"):
        endpoint_for(v)
    said = " ".join(delivery._try(v, project))
    assert "modal volume get opentrain jobs/8da4/merged" in said and "PeftModel" not in said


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
                               (14, "vllm serve Qwen/Q --lora-modules coder=/p/models/local/v1/adapter"),
                               (15, "python -I /p/serve/tied.py uv run mlx_lm.server --model Qwen/Q --port 1"),
                               (16, "python -I /p/serve/tied.py uv run mlx_lm.server --model /p/models/local/v1/mlx")])
    # the uv launcher is not a second server; an eval's untrained model (15) is listed by what holds it, its version
    # (16) by the server under it
    assert [i.id for i in items] == ["pid:11", "pid:12", "pid:14", "pid:15"]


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
    monkeypatch.setattr(local, "_kill_group", lambda pid, **k: killed.append(pid))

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


# ------------------------------------------------------------------------------- the server an eval needs


MLX = """
import json, os, pathlib, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
arg = lambda k: sys.argv[sys.argv.index(k) + 1]
model, here = arg("--model"), pathlib.Path(__file__).parent
with open(here / "started", "a") as fh:
    fh.write(f"{os.getpid()} {model} {arg('--chat-template-args') if '--chat-template-args' in sys.argv else ''}\\n")
busy, lock = [0], threading.Lock()
class Server(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def say(self, code, out):
        body = json.dumps(out).encode()
        self.send_response(code); self.send_header("Content-Length", str(len(body))); self.end_headers()
        self.wfile.write(body)
    def do_GET(self):  # as mlx_lm 0.32.2: a model with one weights file is not listed, one still downloading is
        self.say(200, {"data": [] if "single" in model else [{"id": model}]})
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        if "missing" in model:
            print("ERROR - mlx_lm.server generation thread died: 401 Repository Not Found", flush=True)
            print("Traceback (most recent call last):", flush=True)
            return self.say(404, {"error": "generation thread died"})
        if "crash" in model:
            print("[METAL] Insufficient Memory", flush=True)
            os._exit(9)
        while "slow" in model and not (here / "loaded").exists():
            time.sleep(0.05)
        with lock:
            busy[0] += 1
            (here / "peak").write_text(str(max(busy[0], int((here / "peak").read_text() or 0) if (here / "peak").exists() else 0)))
        time.sleep(0.05)
        with lock:
            busy[0] -= 1
        self.say(200, {"choices": [{"message": {"content": "ok"}}], "usage": {}})
ThreadingHTTPServer(("127.0.0.1", int(arg("--port"))), Server).serve_forever()
"""
"""What ``mlx_lm.server`` does while it downloads, loads, fails to load and answers, without a model."""


@pytest.fixture
def mlx(project, tmp_path, monkeypatch):
    """Evals here start real processes, of the stand-in for MLX's server. Gives what was started: ``(pid, model, args)``."""
    script = tmp_path / "mlx_stand_in.py"
    script.write_text(MLX)
    monkeypatch.setattr(local, "_uv", lambda deps: [sys.executable, str(script)])
    monkeypatch.setattr(local, "default_runtime", lambda: "mlx")
    monkeypatch.setattr(local, "mlx", lambda state, version, quant=None: _weights(tmp_path))

    def started():
        f = tmp_path / "started"
        rows = [line.split(" ", 2) for line in f.read_text().splitlines()] if f.exists() else []
        return [(int(pid), m, args) for pid, m, args in rows]

    yield started
    for pid, *_ in started():
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(pid, 9)


def _weights(tmp_path):
    out = tmp_path / "weights"
    out.mkdir(exist_ok=True)
    return out


def _trained_here(project):
    return Registry(project).add(run_id=None, base_model="Qwen/Qwen3.5-0.8B", backend="local", checkpoint="/tmp/ad").version


def _until(what, seconds=10.0):
    end = time.time() + seconds
    while time.time() < end:
        if what():
            return True
        time.sleep(0.05)
    return False


def _gone(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def _ask(project, target, **kw):
    from opentrain.kernel import complete

    return complete.complete(target, [{"role": "user", "content": "hi"}], state=project, **kw)


def test_an_eval_starts_the_server_of_a_version_trained_here_and_stops_it(project, mlx):
    v = _trained_here(project)
    with local.scoring(project, v):
        with local.scoring(project, v):  # a second eval of it at the same time: one server
            assert _ask(project, v).text == "ok"
        assert _ask(project, v).text == "ok"  # still up for the first
    [(pid, *_)] = mlx()
    assert _until(lambda: _gone(pid))


def test_a_server_the_person_started_is_left_up(project, mlx):
    v = _trained_here(project)
    rec = local.run(project, v, port=local._free_port())
    with local.scoring(project, v):
        assert _ask(project, v).text == "ok"
    assert len(mlx()) == 1 and local._answers(rec["base_url"]) is not None
    assert local.stop(project, v)


def test_a_server_the_person_starts_during_an_eval_is_left_up(project, mlx):
    v = _trained_here(project)
    with local.scoring(project, v):
        rec = local.run(project, v, port=local._free_port())
        assert _ask(project, v).text == "ok"  # the eval keeps its own
        assert not any(_gone(pid) for pid, *_ in mlx())
    assert local._answers(rec["base_url"]) is not None
    assert Registry(project).get(v).serving["local"] == rec
    assert local.stop(project, v)


def test_only_models_of_this_machine_get_a_server(project, mlx):
    for target in ("modal/Qwen/Qwen3.5-0.8B", "claude-code/haiku", "v1", "v99"):  # v1: trained on Modal
        with local.scoring(project, target):
            pass
    assert mlx() == []


def test_an_untrained_model_mlx_does_not_list_answers_while_it_is_scored(project, mlx):
    from opentrain.kernel import complete
    from opentrain.kernel.tools.data import usd_estimate

    target = "local/org/single-file"
    with local.scoring(project, target):
        assert _ask(project, target).text == "ok"
    [(pid, *_)] = mlx()
    assert _until(lambda: _gone(pid))
    with pytest.raises(complete.CompletionError, match="run an eval of it"):
        _ask(project, target)
    assert usd_estimate(project, target, 100) == 0.0


def test_a_model_that_does_not_load_ends_the_eval_at_once_with_the_reason(project, mlx):
    t0 = time.time()
    with pytest.raises(local.LocalError, match="did not load(.|\\n)*401 Repository Not Found$"):
        with local.scoring(project, "local/org/missing-single"):
            pass
    assert time.time() - t0 < 20
    [(pid, *_)] = mlx()
    assert _until(lambda: _gone(pid)) and not local._scoring


def test_a_server_that_crashes_while_it_loads_says_so(project, mlx, tmp_path, monkeypatch):
    with pytest.raises(local.LocalError, match="Insufficient Memory"):
        with local.scoring(project, "local/org/crash"):
            pass
    monkeypatch.setattr(local, "mlx", lambda state, version, quant=None: tmp_path / "crash")
    with pytest.raises(local.LocalError, match="Insufficient Memory"):  # and for `model run`
        local.run(project, _trained_here(project), port=local._free_port())
    assert _until(lambda: all(_gone(pid) for pid, *_ in mlx())) and not local._scoring


def test_an_eval_waits_only_for_its_own_server_and_a_cancel_ends_the_wait(project, mlx, tmp_path):
    """A model that is still downloading (listed already) holds up neither another eval nor a cancel."""
    v, stop, ended = _trained_here(project), threading.Event(), []

    def score_slow(who):
        try:
            with local.scoring(project, "local/org/slow", None, stop.is_set):
                ended.append((who, "ready"))
        except local.LocalError as exc:
            ended.append((who, str(exc)))

    slow = [threading.Thread(target=score_slow, args=(n,)) for n in range(2)]  # one starts it, one waits for it
    for th in slow:
        th.start()
    assert _until(lambda: any(m == "org/slow" for _, m, _ in mlx()))
    with local.scoring(project, v):
        assert _ask(project, v).text == "ok"
    assert ended == [] and local.version_endpoint(project, v) is None  # the other eval began, answered and left
    stop.set()
    for th in slow:
        th.join(timeout=20)
    assert sorted(ended) == [(0, "cancelled"), (1, "cancelled")] and not local._scoring
    assert _until(lambda: all(_gone(pid) for pid, *_ in mlx()))


@pytest.mark.parametrize("target", ["local/org/a", "version"])
def test_a_server_that_dies_during_an_eval_does_not_lose_its_answers(project, mlx, target):
    target = _trained_here(project) if target == "version" else target
    with local.scoring(project, target):
        os.kill(mlx()[0][0], 9)
        assert _until(lambda: _gone(mlx()[0][0]))
    with local.scoring(project, target):  # and the next eval gets a new one
        assert _ask(project, target).text == "ok"


def test_evals_that_share_an_mlx_server_share_what_it_queues(project, mlx, tmp_path):
    target = "local/org/a"
    with local.scoring(project, target), local.scoring(project, target):
        with ThreadPoolExecutor(12) as pool:
            assert [r.text for r in pool.map(lambda _: _ask(project, target), range(36))] == ["ok"] * 36
    assert len(mlx()) == 1 and int((tmp_path / "peak").read_text()) == local.MLX_AT_ONCE


def test_two_thinking_settings_get_a_server_each(project, mlx):
    target = "local/Qwen/Qwen3.5-0.8B"
    with local.scoring(project, target, False), local.scoring(project, target, True):
        off, on = (local.base_endpoint("Qwen/Qwen3.5-0.8B", x).base_url for x in (False, True))
        assert off != on
        assert _ask(project, target, thinking=True).text == "ok"
    assert [json.loads(a)["enable_thinking"] for *_, a in mlx()] == [False, True]


@contextlib.contextmanager
def _held(tmp_path, script):
    """``script`` as an eval's server, started by another process: ``(that process, the pid gpus lists, script's sleep)``."""
    code = ("import sys, time, pathlib; from opentrain.serve import local;"
            "p = local._spawn(['sh', '-c', sys.argv[1]], pathlib.Path(sys.argv[2]), tied=True);"
            "print(p.pid, flush=True); time.sleep(60)")
    kid = tmp_path / "kid"
    holder = subprocess.Popen([sys.executable, "-c", code, f"sleep 60 & echo $! > {kid}; {script}", str(tmp_path / "log")],
                              stdout=subprocess.PIPE, text=True)
    try:
        tied = int(holder.stdout.readline())
        assert _until(lambda: kid.exists() and kid.read_text().strip())
        yield holder, tied, int(kid.read_text())
    finally:
        holder.kill()
        holder.wait(timeout=10)


@pytest.mark.parametrize("how", ["SIGKILL", "SIGTERM"])
def test_an_evals_server_ends_with_the_process_that_started_it(tmp_path, how):
    with _held(tmp_path, "wait") as (holder, tied, server):
        assert not _gone(server)
        holder.send_signal(getattr(signal, how))
        holder.wait(timeout=10)
        assert _until(lambda: _gone(server) and _gone(tied))


def test_an_evals_server_ends_with_what_holds_it_and_with_its_launcher(tmp_path):
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
    with _held(tmp_path / "a", "wait") as (_, tied, server):
        os.kill(tied, signal.SIGTERM)  # the pid `opentrain gpus` lists
        assert _until(lambda: _gone(server))
    with _held(tmp_path / "b", "exit 3") as (_, _, server):
        assert _until(lambda: _gone(server))


def test_gpus_stops_an_evals_server_that_another_process_started(tmp_path):
    from opentrain.serve import gpus

    with _held(tmp_path, "wait") as (_, tied, server):
        t0 = time.time()
        assert gpus.kill_group(tied) == (True, f"process {tied} stopped")  # exited, not collected by its starter
        assert time.time() - t0 < 5 and _until(lambda: _gone(server))


DEAF = "(trap '' TERM; exec sleep 60) & echo $! > {kid}; sleep 0.5; "  # what is started here ignores SIGTERM


def _kid(path):
    assert _until(lambda: path.exists() and path.read_text().strip())
    return int(path.read_text())


def test_a_server_that_ignores_sigterm_ends_after_its_launcher_exited(tmp_path):
    from opentrain.serve import tied

    proc = subprocess.Popen([sys.executable, "-c", "import sys, tied; tied.GRACE = 1; tied.main(sys.argv[1:])", "sh", "-c",
                             DEAF.format(kid=tmp_path / "kid") + "exit 3"], stdin=subprocess.PIPE, start_new_session=True,
                            cwd=Path(tied.__file__).parent)
    server = _kid(tmp_path / "kid")
    try:
        assert proc.wait(timeout=10) == 3  # still what the launcher said
        assert _until(lambda: _gone(server))
    finally:
        if not _gone(server):
            os.kill(server, signal.SIGKILL)


def test_a_group_is_stopped_only_once_all_of_it_is(tmp_path):
    """Its leader exits on SIGTERM and its own parent has not collected it; what the leader started ignores SIGTERM."""
    from opentrain.serve import gpus

    holder = subprocess.Popen([sys.executable, "-c", "import subprocess, sys, time; p = subprocess.Popen(['sh', '-c', "
                               "sys.argv[1]], start_new_session=True); print(p.pid, flush=True); time.sleep(60)",
                               DEAF.format(kid=tmp_path / "kid") + "wait"], stdout=subprocess.PIPE, text=True)
    leader, server = int(holder.stdout.readline()), _kid(tmp_path / "kid")
    try:
        time.sleep(0.6)
        assert gpus.kill_group(leader, grace=1) == (True, f"process {leader} stopped")
        assert _gone(server)
    finally:
        holder.kill()
        holder.wait(timeout=10)
        if not _gone(server):
            os.kill(server, signal.SIGKILL)


def test_an_eval_does_not_wait_out_the_grace_of_a_server_that_stopped(tmp_path):
    proc = local._spawn(["sleep", "60"], tmp_path / "log", tied=True)
    t0 = time.time()
    local._end(proc)
    assert time.time() - t0 < 5 and proc.returncode is not None
    failed = local._spawn(["sh", "-c", "exit 3"], tmp_path / "log", tied=True)
    assert failed.wait(timeout=10) == 3  # what the start's error names


def test_stopping_a_server_this_process_started_leaves_nothing_behind():
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    assert local._kill_group(proc.pid)  # its exit is not collected yet: macOS then refuses the next signal
    assert proc.wait(timeout=5) != 0


def test_an_mlx_server_is_asked_no_more_at_once_than_it_queues(project, monkeypatch):
    from opentrain.evals import datasets

    monkeypatch.delenv("OPENTRAIN_EVAL_CONCURRENCY", raising=False)
    v = Registry(project).add(run_id=None, base_model="Qwen/Qwen3.5-0.8B", backend="local", checkpoint="/tmp/ad").version
    monkeypatch.setattr(local, "default_runtime", lambda: "mlx")
    assert {datasets.concurrency(t, project) for t in ("local/Qwen/Qwen3.5-0.8B", v)} == {4}
    monkeypatch.setattr(local, "default_runtime", lambda: "vllm")
    assert datasets.concurrency(v, project) == datasets.DEFAULT_CONCURRENCY
