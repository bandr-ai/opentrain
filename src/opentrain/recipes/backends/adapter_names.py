"""Will the serving engine use the adapter? Its LoRA layer names against the base checkpoint's tensor names.

An adapter whose module paths are not the checkpoint's is skipped by vLLM without an error, and the shipped model
scores like the base. The usual cause is a module prefix: a loader that builds only the language model saves
``model.layers.*`` while the checkpoint (a multimodal one, Qwen3.5) names ``model.language_model.layers.*``, or the
other way round. ``align`` checks, renames the adapter's keys when the two differ only by such a prefix, checks
again, and says how many layers match. Compared by name only, read from safetensors headers (a few kilobytes, never
the weights), for any architecture.

Standard library only: shipped next to every runner and OpenTrain's own GPU loops (no OpenTrain on the GPU), and
used on this machine by the script safety net (``kernel.script_run``).
"""

from __future__ import annotations

import json
import os
import re
import struct
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

LORA_TAIL = re.compile(r"\.lora_(?:A|B|embedding_A|embedding_B|magnitude_vector)(?:\.[\w-]+)?\.weight$|"
                       r"\.lora_(?:A|B)$")
PEFT_PREFIX = "base_model.model."


def safetensors_names(read: Callable[[int, int], bytes]) -> list[str]:
    """Tensor names from a safetensors header, read by ``read(start, length)``: 8 bytes of header length, then
    the JSON header. The weights themselves are never read."""
    (n,) = struct.unpack("<Q", read(0, 8))
    if n > 100_000_000:
        raise ValueError("not a safetensors header")
    return [k for k in json.loads(read(8, n)) if k != "__metadata__"]


def local_read(path: Path | str) -> Callable[[int, int], bytes]:
    def read(start: int, length: int) -> bytes:
        with open(path, "rb") as f:
            f.seek(start)
            return f.read(length)
    return read


def hub_get(url: str, start: int | None = None, length: int | None = None, timeout: float = 20) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "opentrain"})
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    if start is not None and length is not None:
        req.add_header("Range", f"bytes={start}-{start + length - 1}")
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - a fixed https host
        return r.read()


def _cached(base: str) -> list[str] | None:
    """The names from the Hugging Face cache, where a GPU run that loaded the model has its files."""
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    idx = try_to_load_from_cache(base, "model.safetensors.index.json")
    if isinstance(idx, str):
        return list(json.loads(Path(idx).read_text()).get("weight_map") or {})
    one = try_to_load_from_cache(base, "model.safetensors")
    if isinstance(one, str):
        return safetensors_names(local_read(one)) or None
    return None


def base_names(base: str, fetch: Any = None) -> list[str] | None:
    """The tensor names of a base model's checkpoint: its local folder, the Hugging Face cache, else the hub's index
    and safetensors headers. None when they cannot be read."""
    local = Path(base).expanduser()
    try:
        if local.is_dir():
            idx = local / "model.safetensors.index.json"
            if idx.is_file():
                return list(json.loads(idx.read_text()).get("weight_map") or {})
            files = sorted(local.glob("*.safetensors"))
            return [k for f in files for k in safetensors_names(local_read(f))] or None
        if base.count("/") != 1 or base.startswith(("/", ".")):
            return None
        if fetch is None:
            try:
                if seen := _cached(base):
                    return seen
            except Exception:  # noqa: BLE001 - a cache it cannot read: the hub
                pass
        fetch = fetch or hub_get
        root = f"https://huggingface.co/{base}/resolve/main/"
        try:
            return list(json.loads(fetch(root + "model.safetensors.index.json")).get("weight_map") or {})
        except Exception:  # noqa: BLE001 - a model in one file has no index
            return safetensors_names(lambda a, n: fetch(root + "model.safetensors", a, n)) or None
    except Exception:  # noqa: BLE001 - offline, gated, or not safetensors: said as not checked
        return None


def module(name: str) -> str:
    return re.sub(r"\.(?:weight|bias)$", "", name)


def lora_module(key: str) -> str | None:
    """The module an adapter tensor trains (``model.layers.0.self_attn.q_proj``), or None for another tensor."""
    if "lora_" not in key:
        return None
    m = LORA_TAIL.sub("", key)
    return m[len(PEFT_PREFIX):] if m.startswith(PEFT_PREFIX) else m


def _files(adapter_dir: Path) -> list[Path]:
    return sorted(Path(adapter_dir).glob("adapter_model*.safetensors"))


def adapter_modules(adapter_dir: Path) -> list[str]:
    keys = [k for f in _files(adapter_dir) for k in safetensors_names(local_read(f))]
    return sorted({m for k in keys if (m := lora_module(k))})


def prefix_fix(mods: list[str], have: set[str]) -> tuple[str, str] | None:
    """``(old, new)``: the one leading module path that, swapped, makes every adapter module one the checkpoint has
    (``("model.", "model.language_model.")``); None when no single swap does."""
    miss = [m for m in mods if m not in have]
    if not miss:
        return None
    parts = miss[0].split(".")
    for i in range(len(parts)):  # the longest shared tail first: the smallest change
        tail = ".".join(parts[i:])
        old = ".".join(parts[:i]) + ("." if i else "")
        news = sorted({h[: len(h) - len(tail)] for h in have if h == tail or h.endswith("." + tail)}, key=len)
        for new in news:
            if new == old:
                continue
            fixed = [new + m[len(old):] if m.startswith(old) else m for m in mods]
            if all(f in have for f in fixed):
                return old, new
    return None


def _rewrite(path: Path, rename: Callable[[str], str]) -> int:
    """Rename the tensors of one safetensors file in place: a new header, the same bytes after it (offsets are
    relative to the data, so they hold). Returns how many names changed."""
    raw = path.read_bytes()
    (n,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8:8 + n])
    out, changed = {}, 0
    for k, v in header.items():
        new = k if k == "__metadata__" else rename(k)
        changed += new != k
        out[new] = v
    if not changed:
        return 0
    text = json.dumps(out, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(struct.pack("<Q", len(text)) + text + raw[8 + n:])
    tmp.replace(path)
    return changed


def config(adapter_dir: Path | str) -> dict[str, Any]:
    """An adapter's ``adapter_config.json``; {} when it has none."""
    try:
        return json.loads((Path(adapter_dir) / "adapter_config.json").read_text())
    except (OSError, ValueError):
        return {}


def shape(adapter_dir: Path | str) -> dict[str, Any]:
    """The LoRA a run takes on to go on from a saved adapter: ``r``, ``lora_alpha`` and ``target_modules``, so its
    weights add what they added there (rank-stabilized scaling as the plain alpha that scales the same). Raises on
    what these three do not say, which would start the run from other weights than that version's."""
    c = config(adapter_dir)
    r = int(c.get("r") or 0)
    odd = [k for k in ("use_dora", "rank_pattern", "alpha_pattern", "modules_to_save") if c.get(k)]
    if not r or odd:
        raise ValueError(f"cannot go on from the adapter at {adapter_dir}: "
                         + (f"it uses {', '.join(odd)}, which a run here cannot take on" if odd else "it names no rank"))
    alpha = float(c.get("lora_alpha") or r) * (r ** 0.5 if c.get("use_rslora") else 1.0)
    return {"r": r, "lora_alpha": int(alpha) if alpha == int(alpha) else alpha, "target_modules": c.get("target_modules")}


def has_vision_layers(adapter_dir: Path | str) -> bool:
    """Whether a saved adapter also trains a vision-language model's image side (a module path that names it)."""
    names = [k for f in _files(Path(adapter_dir)) for k in safetensors_names(local_read(f))]
    return any(re.search(r"(?:^|[._])(?:vision|visual|image)", k) for k in names)


def into_model(model: Any, adapter_dir: Path | str) -> int:
    """Put a saved adapter's weights into ``model``, which already carries a fresh LoRA of the same shape, so training
    goes on from them. PEFT drops a tensor it has no place for without an error, and the run would then start from
    the base model unsaid: every tensor is checked first, its module prefix swapped back when ``align`` renamed it
    for the served checkpoint. Returns how many tensors were loaded; raises when the two do not cover the same layers."""
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    files = _files(Path(adapter_dir))
    if not files:
        raise ValueError(f"no adapter_model.safetensors in {adapter_dir} to start from")
    state = {k: v for f in files for k, v in load_file(str(f)).items()}
    mine = {k: tuple(v.shape) for k, v in get_peft_model_state_dict(model).items() if "lora_" in k}
    mods = sorted({m for k in state if (m := lora_module(k))})
    if fix := prefix_fix(mods, {m for k in mine if (m := lora_module(k))}):
        old, new = fix
        lead = lambda k: PEFT_PREFIX if k.startswith(PEFT_PREFIX) else ""  # noqa: E731
        state = {(lead(k) + new + k[len(lead(k)) + len(old):]
                  if (lora_module(k) or "").startswith(old) else k): v for k, v in state.items()}
    theirs = {k: tuple(v.shape) for k, v in state.items() if "lora_" in k}
    if theirs != mine:
        off = sorted(k for k in {*theirs, *mine} if theirs.get(k) != mine.get(k))
        raise ValueError(f"the adapter at {adapter_dir} does not fit this run's LoRA: {len(off)} of "
                         f"{len({*theirs, *mine})} tensors differ in name or shape ({', '.join(off[:3])}). Train it on "
                         "the same layers and rank")
    set_peft_model_state_dict(model, state)
    return len(theirs)


def rename(adapter_dir: Path, old: str, new: str) -> int:
    """Swap the module prefix ``old`` for ``new`` in every LoRA tensor's name, and in ``adapter_config.json``'s
    target paths that name it. Returns how many tensors were renamed."""
    def one(key: str) -> str:
        m = lora_module(key)
        if m is None or not m.startswith(old):
            return key
        lead = PEFT_PREFIX if key.startswith(PEFT_PREFIX) else ""
        return lead + new + key[len(lead) + len(old):]

    n = sum(_rewrite(f, one) for f in _files(adapter_dir))
    cfg = Path(adapter_dir) / "adapter_config.json"
    try:
        c = json.loads(cfg.read_text())
    except (OSError, ValueError):
        return n
    t = c.get("target_modules")
    if isinstance(t, str) and old and old in t:
        c["target_modules"] = t.replace(old, new)
    elif isinstance(t, list) and any(isinstance(x, str) and x.startswith(old) and old for x in t):
        c["target_modules"] = [new + x[len(old):] if isinstance(x, str) and x.startswith(old) else x for x in t]
    else:
        return n
    cfg.write_text(json.dumps(c, indent=2))
    return n


def match(adapter_dir: Path, base: str, fetch: Any = None, names: list[str] | None = None) -> dict[str, Any]:
    """``{checked, matched, of, miss, why}``: how many of the adapter's LoRA modules the checkpoint names."""
    adapter_dir = Path(adapter_dir)
    if not _files(adapter_dir):
        return {"checked": False, "why": "no adapter_model.safetensors"}
    try:
        mods = adapter_modules(adapter_dir)
    except (OSError, ValueError, struct.error):
        return {"checked": False, "why": "its weights file could not be read"}
    if not mods:
        return {"checked": False, "why": "no LoRA layers named in it"}
    names = names if names is not None else base_names(base, fetch)
    if not names:
        return {"checked": False, "why": "its tensor names could not be read here", "of": len(mods)}
    have = {module(n) for n in names}
    hit = [m for m in mods if m in have]
    return {"checked": True, "matched": len(hit), "of": len(mods), "mods": mods, "have": have,
            "miss": next((m for m in mods if m not in have), None)}


def align(adapter_dir: Path | str, base: str, fetch: Any = None) -> dict[str, Any]:
    """Check the adapter against the served checkpoint, rename its keys when they differ only by a module prefix,
    and check again. ``{ok, matched, of, renamed, note}``; ``ok`` None when it could not be checked."""
    adapter_dir = Path(adapter_dir)
    first = match(adapter_dir, base, names=["-"])  # the adapter alone first: nothing to fetch without LoRA layers
    names = base_names(base, fetch) if first.get("checked") else None
    if names:
        first = match(adapter_dir, base, names=names)
    if not first.get("checked") or not names:
        why = first.get("why") if not first.get("checked") else "the base checkpoint's tensor names could not be read here"
        return {"ok": None, "note": f"whether the adapter's layer names match the served checkpoint was not checked "
                                    f"({why})"}
    renamed, fix = 0, None
    if first["matched"] < first["of"] and (fix := prefix_fix(first["mods"], first["have"])):
        renamed = rename(adapter_dir, *fix)
        first = match(adapter_dir, base, names=names)
    n, of = first["matched"], first["of"]
    out: dict[str, Any] = {"ok": n == of, "matched": n, "of": of, "renamed": renamed}
    moved = (f" (renamed {renamed} tensors from {fix[0] or '<none>'}* to {fix[1]}*)" if renamed and fix else "")
    if n == of:
        out["note"] = f"{n} of {of} adapter layers match the served checkpoint{moved}"
    else:
        out["note"] = (f"only {n} of {of} adapter layers match the served checkpoint (e.g. {first['miss']} is not in "
                       f"{base}){moved}: the rest are ignored when it is served, so the served model scores like the "
                       "base where they are missing")
    return out


if __name__ == "__main__":  # python adapter_names.py <adapter dir> <base model>: what a GPU run prints at save
    import sys

    print(json.dumps(align(sys.argv[1], sys.argv[2])))
