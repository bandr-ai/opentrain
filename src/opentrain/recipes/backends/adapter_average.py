"""One LoRA adapter whose effect is the average of several adapters' on the same base model.

A LoRA layer adds ``scale * B @ A`` to a weight. Averaging the A and B matrices one by one is not the average of what
they add, so the factors are stacked instead: ``B' = [w1 s1 B1, w2 s2 B2, ...]``, ``A' = [A1; A2; ...]``, which adds
exactly the weighted average. Its rank is the sum of theirs; above ``max_rank`` (what the server loads) each layer
is cut to its largest singular directions, and what that lost is measured and returned.

Shipped to a Modal CPU container as it stands (``opentrain_modal.average_adapters``): torch and safetensors only.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def _load(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    from safetensors.torch import load_file

    cfg = json.loads((path / "adapter_config.json").read_text())
    odd = [k for k in ("use_dora", "rank_pattern", "alpha_pattern", "modules_to_save") if cfg.get(k)]
    if odd:
        raise ValueError(f"{path.name} uses {', '.join(odd)}, which this average does not cover")
    files = sorted(path.glob("adapter_model*.safetensors"))
    if not files:
        raise ValueError(f"{path.name} has no adapter_model.safetensors")
    return cfg, {k: v for f in files for k, v in load_file(str(f)).items()}


def _scale(cfg: dict[str, Any]) -> float:
    r = int(cfg["r"])
    return float(cfg.get("lora_alpha") or r) / (math.sqrt(r) if cfg.get("use_rslora") else r)


def average(dirs: list[str], out: str, *, max_rank: int = 64) -> dict[str, Any]:
    """Write the equal-weight average of the adapters in ``dirs`` to ``out``. Returns its ``rank`` and ``lost``, the
    share of the average (Frobenius norm, all layers) that fitting it into ``max_rank`` cut away: 0.0 when exact."""
    import torch
    from safetensors.torch import save_file

    if len(dirs) < 2:
        raise ValueError("an average needs at least two adapters")
    parts = [_load(Path(d)) for d in dirs]
    keys = set(parts[0][1])
    for d, (_, state) in zip(dirs[1:], parts[1:]):
        if set(state) != keys:
            raise ValueError(f"{Path(d).name} and {Path(dirs[0]).name} do not cover the same layers "
                             f"({len(set(state) ^ keys)} tensors are in only one of them)")
    downs = sorted(k for k in keys if ".lora_A." in k)
    if len(downs) * 2 != len(keys) or any(k.replace(".lora_A.", ".lora_B.") not in keys for k in downs):
        raise ValueError("these adapters hold more than LoRA A and B matrices, which this average does not cover")
    full = sum(int(cfg["r"]) for cfg, _ in parts)
    rank, w = min(full, int(max_rank)), 1.0 / len(parts)
    state, kept, whole = {}, 0.0, 0.0
    for ka in downs:
        kb = ka.replace(".lora_A.", ".lora_B.")
        if any(s[ka].dim() != 2 or s[kb].dim() != 2 for _, s in parts):
            raise ValueError(f"{ka} is not a linear layer's LoRA, which this average does not cover")
        a = torch.cat([s[ka].double() for _, s in parts], 0)
        b = torch.cat([w * _scale(cfg) * s[kb].double() for cfg, s in parts], 1)
        if rank < full:  # the singular values of B @ A from its small factors: never the whole weight
            qb, rb = torch.linalg.qr(b)
            qa, ra = torch.linalg.qr(a.T)
            u, sv, vh = torch.linalg.svd(rb @ ra.T, full_matrices=False)
            whole += float((sv ** 2).sum())
            kept += float((sv[:rank] ** 2).sum())
            root = sv[:rank].sqrt()
            n = root.numel()
            a, b = (root[:, None] * vh[:rank]) @ qa.T, (qb @ u[:, :rank]) * root
            if n < rank:  # a layer smaller than the rank: the rest of it adds nothing
                a = torch.cat([a, a.new_zeros(rank - n, a.shape[1])], 0)
                b = torch.cat([b, b.new_zeros(b.shape[0], rank - n)], 1)
        like = parts[0][1]
        state[ka] = a.to(like[ka].dtype).contiguous()
        state[kb] = b.to(like[kb].dtype).contiguous()
    cfg = {**parts[0][0], "r": rank, "lora_alpha": rank, "use_rslora": False}  # the scales are in B already
    Path(out).mkdir(parents=True, exist_ok=True)
    save_file(state, str(Path(out) / "adapter_model.safetensors"), metadata={"format": "pt"})
    (Path(out) / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
    lost = math.sqrt(max(0.0, 1.0 - kept / whole)) if whole else 0.0
    return {"rank": rank, "lost": round(lost, 4), "layers": len(downs)}
