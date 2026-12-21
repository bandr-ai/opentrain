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
        if re.match(rf"(.*\.)?({pat})$", module):  # grouped as PEFT does, so ``q_proj|v_proj`` anchors both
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
    r0 = int(cfg["r"] if cfg.get("r") is not None else 8)
    a0 = float(cfg["lora_alpha"] if cfg.get("lora_alpha") is not None else 8)  # 0 is a zero update, not unset
    rslora, fifo = bool(cfg.get("use_rslora")), bool(cfg.get("fan_in_fan_out"))

    files = sorted(adapter.glob("adapter_model*.safetensors"))
    if not files:
        fail(f"no adapter_model.safetensors in {adapter}")
    lora: dict[str, dict[str, torch.Tensor]] = {}  # module -> {"A": .., "B": .., "emb": bool}
    full: dict[str, torch.Tensor] = {}  # base key -> tensor that replaces it (modules_to_save)
    for f in files:
        with safe_open(str(f), "pt") as fh:
            for k in fh.keys():
                # PEFT saves a targeted embedding's own weights as ``<module>.base_layer.weight``
                name = k.removeprefix(PREFIX).replace(".base_layer.", ".")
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
    base_cfg = json.loads((src / "config.json").read_text()) if (src / "config.json").is_file() else {}
    tied = bool(base_cfg.get("tie_word_embeddings", (base_cfg.get("text_config") or {}).get("tie_word_embeddings")))
    head_absent = tied and "lm_head.weight" not in weight_map

    def base_key(path: str) -> str:
        """The base tensor a module's weight is: the same name, else the one base key that holds the adapter's
        names in order with more between (an adapter trained on the text model of a vision-language checkpoint
        names ``model.layers``, the checkpoint ``model.language_model.layers``)."""
        want = f"{path}.weight" if not path.endswith((".weight", ".bias")) else path
        if want in weight_map:
            return want
        if head_absent and want == "lm_head.weight":  # tied: the head is the embedding until this adapter changes it
            return want
        parts = want.split(".")
        # the base may wrap the adapter's names in more modules (``model.layers`` in ``model.language_model.layers``)
        # but never drop or swap one: ``language_model.layers.12`` is not ``vision_model.layers.12``
        def wraps(key: str) -> bool:
            kp = key.split(".")
            if kp[0] != parts[0] or kp[-1] != parts[-1]:
                return False
            rest = iter(kp)
            return all(part in rest for part in parts)  # the adapter's names, in order, with others between

        hits = [k for k in keys if wraps(k)]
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
    # the input embedding: the tensor an embedding LoRA targets, else the one named like one (embed_tokens, wte)
    emb_targets = {k for k, slots in plan.items() if any(slot["emb"] for _, slot in slots)}
    emb_hits = sorted(emb_targets) or [k for k in keys if re.search(r"(embed_tokens|\bwte|word_embeddings)\.weight$", k)
                                       and not k.startswith("mtp.")]
    emb_key = emb_hits[0] if len(emb_hits) == 1 else None
    # tied weights that the adapter changes on one side only: give the head its own copy, untie in the config
    untie = tied and emb_key is not None and bool({emb_key, "lm_head.weight"} & (set(plan) | set(replace)))

    out.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():  # config, tokenizer, processor files, chat template, generation config
        if f.is_file() and not f.name.endswith(".safetensors") and f.name != "model.safetensors.index.json":
            shutil.copyfile(f, out / f.name)
    merged = replaced = 0

    def apply(k: str, t):
        nonlocal merged, replaced
        if k in replace:
            if tuple(replace[k].shape) != tuple(t.shape):
                fail(f"{k}: the adapter's saved tensor is {tuple(replace[k].shape)}, the base's {tuple(t.shape)} (a "
                     "resized vocabulary?): not merged here yet")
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
        return t

    shard_names = sorted(set(weight_map.values()))
    for shard in shard_names:
        tensors = {}
        with safe_open(str(src / shard), "pt") as fh:
            meta = fh.metadata() or {}
            for k in fh.keys():
                t = fh.get_tensor(k)
                if untie and head_absent and k == emb_key:  # the head as it was, before the embedding changes
                    tensors["lm_head.weight"] = apply("lm_head.weight", t.clone()).contiguous()
                tensors[k] = apply(k, t).contiguous()
        save_file(tensors, str(out / shard), metadata={**meta, "format": "pt"})
    if index.is_file():
        idx = json.loads(index.read_text())
        if untie and head_absent:
            idx["weight_map"]["lm_head.weight"] = weight_map[emb_key]
        (out / index.name).write_text(json.dumps(idx, indent=2) + "\n")
    if untie:
        conf = json.loads((out / "config.json").read_text())
        for c in (conf, conf.get("text_config")):
            if isinstance(c, dict) and "tie_word_embeddings" in c:
                c["tie_word_embeddings"] = False
        conf["tie_word_embeddings"] = False
        (out / "config.json").write_text(json.dumps(conf, indent=2) + "\n")
    # what training rendered with; a template it carries anywhere replaces every template file of the base's
    trained = [n for n in TOKENIZER_FILES if (adapter / n).is_file()]
    has_template = any(n.startswith("chat_template") for n in trained) or (
        "tokenizer_config.json" in trained and "chat_template" in json.loads((adapter / "tokenizer_config.json").read_text()))
    if has_template:
        for n in ("chat_template.jinja", "chat_template.json"):
            if n not in trained:
                (out / n).unlink(missing_ok=True)
        if "tokenizer_config.json" not in trained and (out / "tokenizer_config.json").is_file():
            tc = json.loads((out / "tokenizer_config.json").read_text())
            if tc.pop("chat_template", None) is not None:
                (out / "tokenizer_config.json").write_text(json.dumps(tc, indent=2) + "\n")
    for name in trained:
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
