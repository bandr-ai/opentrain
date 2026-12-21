"""Merge a PEFT LoRA adapter into its base model's safetensors, with no model class loaded.

Run as a script in its own environment (``serve.local`` starts it with ``uv run --with torch,safetensors,
huggingface_hub``), so OpenTrain's own environment needs none of those, and any architecture works, including
ones the installed transformers does not know: the merge is ``W += scale * B @ A`` on the stored tensors.

    python merge_lora.py <adapter folder> <base model: Hugging Face id or folder> <out folder>

The out folder gets the base's files (config, tokenizer, processor files) with the merged shards, then the
adapter's own tokenizer and chat template on top: those are what the model was trained with. It prints one JSON
line at the end: ``{"merged": n, "replaced": n, "shards": n, "out": ...}``.

Supported: LoRA (``lora_A``/``lora_B``) on linear layers and embeddings (``lora_embedding_A``/``_B``),
``use_rslora``, ``fan_in_fan_out``, ``rank_pattern``/``alpha_pattern``, and ``modules_to_save`` (stored as full
tensors, which replace the base's). Refused, with the reason: DoRA, and adapters on raw parameters
(``target_parameters``), whose merge is not a plain matrix product.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

PREFIX = "base_model.model."
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja",
                   "chat_template.json", "added_tokens.json", "vocab.json", "merges.txt", "tokenizer.model")
"""Files the adapter folder may carry from training; they win over the base's."""


def fail(msg: str) -> None:
    print(json.dumps({"error": msg}), flush=True)
    sys.exit(1)


def base_folder(base: str) -> Path:
    p = Path(base).expanduser()
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(base, allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model",
                                                        "*.tiktoken", "*.py"]))


def pattern_value(module: str, patterns: dict, default):
    """PEFT's per-module rank or alpha: the first pattern that matches the end of the module's name."""
    for pat, val in (patterns or {}).items():
        if re.match(rf"(.*\.)?{pat}$", module):
            return val
    return default


def main(adapter_dir: str, base: str, out_dir: str) -> None:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    adapter, out = Path(adapter_dir), Path(out_dir)
    cfg = json.loads((adapter / "adapter_config.json").read_text())
    if cfg.get("peft_type", "LORA") != "LORA":
        fail(f"only LoRA adapters merge here, not {cfg.get('peft_type')}")
    if cfg.get("use_dora"):
        fail("a DoRA adapter: its merge rescales each column, not a plain LoRA sum; serve it unmerged with vLLM")
    if cfg.get("target_parameters"):
        fail("an adapter on raw parameters (target_parameters, MoE experts): not merged here yet")
    r0, a0 = int(cfg.get("r") or 8), float(cfg.get("lora_alpha") or 8)
    rslora, fifo = bool(cfg.get("use_rslora")), bool(cfg.get("fan_in_fan_out"))

    files = sorted(adapter.glob("adapter_model*.safetensors"))
    if not files:
        fail(f"no adapter_model.safetensors in {adapter}")
    lora: dict[str, dict[str, torch.Tensor]] = {}  # module -> {"A": .., "B": .., "emb": bool}
    full: dict[str, torch.Tensor] = {}  # base key -> tensor that replaces it (modules_to_save)
    for f in files:
        with safe_open(str(f), "pt") as fh:
            for k in fh.keys():
                name = k.removeprefix(PREFIX)
                m = re.match(r"(.+)\.(lora_A|lora_B|lora_embedding_A|lora_embedding_B)(?:\.default)?(?:\.weight)?$",
                             name)
                if m:
                    slot = lora.setdefault(m.group(1), {})
                    slot["A" if m.group(2).endswith("A") else "B"] = fh.get_tensor(k)
                    slot["emb"] = "embedding" in m.group(2)
                else:
                    full[re.sub(r"\.modules_to_save(\.default)?", "", name)] = fh.get_tensor(k)

    src = base_folder(base)
    index = src / "model.safetensors.index.json"
    if index.is_file():
        weight_map = json.loads(index.read_text())["weight_map"]
    else:
        shards = sorted(src.glob("*.safetensors"))
        if not shards:
            fail(f"no safetensors weights in {src}")
        weight_map = {}
        for s in shards:
            with safe_open(str(s), "pt") as fh:
                weight_map.update({k: s.name for k in fh.keys()})
    keys = list(weight_map)

    def base_key(path: str) -> str:
        """The base tensor a module's weight is: the same name, else the one base key ending with it (an adapter
        trained on the text model of a vision-language checkpoint names ``model.layers``, the checkpoint
        ``model.language_model.layers``)."""
        want = f"{path}.weight" if not path.endswith((".weight", ".bias")) else path
        if want in weight_map:
            return want
        parts = want.split(".")
        for i in range(1, len(parts) - 1):
            tail = ".".join(parts[i:])
            # under the same top module only: ``model.layers.0`` is not ``mtp.layers.0``
            hits = [k for k in keys if k.split(".")[0] == parts[0] and k.endswith("." + tail)]
            if len(hits) == 1:
                return hits[0]
            if len(hits) > 1:
                fail(f"adapter module {path} matches {len(hits)} base tensors ({hits[:3]}): cannot tell which")
        fail(f"adapter module {path} has no tensor in the base model {base}")
        return ""

    plan: dict[str, list[tuple[str, dict]]] = {}  # base key -> lora slots to add
    for module, slot in lora.items():
        if "A" not in slot or "B" not in slot:
            fail(f"adapter module {module} has only half of its LoRA pair")
        plan.setdefault(base_key(module), []).append((module, slot))
    replace = {base_key(k): v for k, v in full.items()}

    out.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():  # config, tokenizer, processor files, chat template, generation config
        if f.is_file() and not f.name.endswith(".safetensors") and f.name != "model.safetensors.index.json":
            shutil.copyfile(f, out / f.name)
    merged = replaced = 0
    shard_names = sorted(set(weight_map.values()))
    for shard in shard_names:
        tensors = {}
        with safe_open(str(src / shard), "pt") as fh:
            meta = fh.metadata() or {}
            for k in fh.keys():
                t = fh.get_tensor(k)
                if k in replace:
                    t, replaced = replace[k].to(t.dtype), replaced + 1
                for module, slot in plan.get(k, []):
                    r = int(pattern_value(module, cfg.get("rank_pattern"), r0))
                    alpha = float(pattern_value(module, cfg.get("alpha_pattern"), a0))
                    scale = alpha / (r ** 0.5) if rslora else alpha / r
                    a, b = slot["A"].float(), slot["B"].float()
                    delta = (b @ a) * scale  # [out, in] for a linear layer; [dim, vocab] for an embedding
                    if slot["emb"] or fifo:
                        delta = delta.T
                    if delta.shape != t.shape:
                        fail(f"{module}: LoRA update {tuple(delta.shape)} does not fit {k} {tuple(t.shape)}")
                    t = (t.float() + delta).to(t.dtype)
                    merged += 1
                tensors[k] = t.contiguous()
        save_file(tensors, str(out / shard), metadata={**meta, "format": "pt"})
    if index.is_file():
        shutil.copyfile(index, out / index.name)
    for name in TOKENIZER_FILES:  # what training rendered with
        if (adapter / name).is_file():
            shutil.copyfile(adapter / name, out / name)
    want = sum(len(v) for v in plan.values())
    if merged != want or replaced != len(replace):
        fail(f"merged {merged} of {want} LoRA updates and {replaced} of {len(replace)} replaced tensors")
    print(json.dumps({"merged": merged, "replaced": replaced, "shards": len(shard_names), "out": str(out)}),
          flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        fail("usage: merge_lora.py <adapter folder> <base model> <out folder>")
    main(*sys.argv[1:])
