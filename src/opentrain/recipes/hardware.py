"""Which GPUs hold a run (memory), and what is known about the run on each of them.

Memory first: a GPU the run does not fit on fails after its cold start, whatever it costs (the memory is a rule of
thumb from the model's size and shape as the Hub gives them: ``models.resolve``). For each GPU that holds it,
``options`` gives only facts and measurements: its price per hour, its published peak compute, and the run's
minutes and dollars where a run measured its pace on that GPU (a smoke run, earlier runs of this model). Nothing
here guesses how much faster one GPU is than another for this model: on a GPU nothing measured, the row says "not
measured" and gives a range between two bounds from published facts: as fast as the ratio of peak compute allows
(the best case, a run that keeps the GPU busy), and no faster than the GPU the estimate was made for (the worst
case for a bigger GPU, a run its size leaves idle). ``minutes``/``usd`` are the safe end, used for spend holds.

Order: with fewer than two GPUs measured for this run, by published peak compute, highest first (fast by
default). With two or more measured, those first, by measured dollars x minutes, smallest first (speed and cost
weighed on real numbers; a measured GPU both slower and dearer than another measured one, ``dominated``, after
them), then the rest by peak. A run with no choice starts on the first and says so, with the measured trade-offs
(``tradeoffs``: "$3.00 more saves 190 min"); which one to run on is the agent's call. Once a run measured its pace,
``utilization`` says how much of the GPU's peak it used: a big GPU a small model leaves mostly idle shows as such.
"""

from __future__ import annotations

from typing import Any

PEAK_TFLOPS = {"RTX4090": 165, "T4": 65, "L4": 121, "A10": 125, "A100-40GB": 312, "A100-80GB": 312, "L40S": 362, "H100": 989,
               "H200": 989, "B200": 2250}
"""Vendor peak dense bf16 (fp16 for the T4) tensor throughput, TFLOPS, as published: the ceiling a run's use of
the GPU is read against (``utilization``), and the order GPUs nothing measured are listed in."""

def flops_per_token(trainable_share: float | None = None, checkpointing: bool | None = None) -> float:
    """Training compute per token per active parameter: forward 2 and backward through the activations 2, plus
    the weight gradients for the share of parameters that train (2 x share: ~0 for LoRA, 2 for a full fine-tune)
    and one more forward when activations are recomputed (gradient checkpointing). Unknown: LoRA with
    checkpointing, OpenTrain's own default."""
    share = 0.0 if trainable_share is None else max(0.0, min(1.0, float(trainable_share)))
    return 4.0 + 2.0 * share + (2.0 if checkpointing is None or checkpointing else 0.0)


def utilization(active_b: float | None, tokens_per_s: float | None, gpu: str | None,
                trainable_share: float | None = None, checkpointing: bool | None = None,
                devices: int = 1) -> float | None:
    """The share of the GPUs' peak compute a training run uses: ``k * N * tokens/s / (peak * devices)``, with
    ``k`` from what the run measured of itself (``flops_per_token``). Needs only the model's active parameters,
    the GPU and the measured real-token rate, so it reads the same for any model, method or loop. None when any
    is unknown."""
    peak = PEAK_TFLOPS.get(gpu_key(gpu) or "") if gpu else None
    if not (active_b and tokens_per_s and peak):
        return None
    k = flops_per_token(trainable_share, checkpointing)
    return round(k * active_b * 1e9 * tokens_per_s / (peak * 1e12 * max(1, int(devices or 1))), 4)


MEMORY_GB = {"RTX4090": 24, "T4": 16, "L4": 24, "A10": 24, "L40S": 48, "A100-40GB": 40, "A100-80GB": 80, "H100": 80, "H200": 141,
             "B200": 180}
"""GPU memory, GB (vendor figures; Modal's B200 is 180 GB)."""
ASSUMED_B = 8.0
"""The size assumed for a model whose size nothing gives (not the catalog, the Hub or its name), and said so."""
KV_PER_B = 16_000
"""KV-cache bytes per token per billion parameters when the model's shape is unknown, up to 8B (Llama-3-8B: 128 KB a
token); past it the cache grows with the square root of size (Qwen3-32B 256 KB, Llama-3-70B 320 KB)."""
LOGIT_BYTES = 1_200_000
"""Bytes per trained token for the output logits and their gradient in float32, for a ~150k vocabulary."""
ACT_PER_B = 37_000
"""Bytes per trained token per billion parameters for the activations kept with gradient checkpointing."""
CUDA_GB = 3.0
"""What the CUDA context, kernels and allocator take on any GPU before the model does."""


def model_memory(model_id: str) -> dict[str, Any]:
    """What a model holds in GPU memory: ``weights_gb`` (its weights as served, from the Hub's safetensors counts,
    else 2 bytes a parameter), ``kv_per_token`` (bytes, from its layers, KV heads and head size, else ``KV_PER_B``)
    and ``assumed`` (what was not known, in words: "size unknown, assumed 8B"), with ``unknown_because`` (why the
    Hub gave no size). Every model is looked up on the Hub the first time it is sized (a teacher, a judge, a base
    model: whatever is about to be served or trained); the catalog's figure or the name are used only when the Hub
    cannot answer, so no GPU is picked from a name or a rounded record when the model's own figures exist."""
    from opentrain.recipes.models import hub_facts, size_b

    base = model_id.split(":")[0]
    seen, why = hub_facts(base)
    p, assumed = (float(seen["params_b"]) if seen.get("params_b") else size_b(base)), []
    if p is None:
        p = ASSUMED_B
        assumed.append(f"size unknown, assumed {ASSUMED_B:g}B")
    weights = seen.get("weights_gb") or p * 2
    shape = [seen.get(k) for k in ("layers", "kv_heads", "head_dim")]
    kv = (2 * shape[0] * shape[1] * shape[2] * 2 if all(isinstance(x, int) and x > 0 for x in shape)
          else KV_PER_B * p if p <= 8 else KV_PER_B * 8 * (p / 8) ** 0.5)
    return {"params_b": p, "weights_gb": float(weights), "kv_per_token": float(kv), "assumed": assumed,
            **({"unknown_because": why} if assumed and why else {})}


FRAMEWORK_MEMORY = {
    # Unsloth (unsloth.ai/docs, Qwen3.5 and LoRA guides): its gradient checkpointing offloads the kept activations
    # (~30% less memory) and its fused, chunked cross-entropy never holds the whole sequence's float32 logits and
    # their gradient at once. Its Qwen3.5 guide's figures (bf16 LoRA: 4B ~10 GB, 9B ~22 GB at 2048 tokens) sit at or
    # under what this gives with these shares.
    "unsloth": {"activations": 0.7, "logits": 0.15},
}
"""Per training loop, the share of OpenTrain's own loop's activation and logit memory it keeps (rules of thumb from
the framework's docs; a loop not listed counts as OpenTrain's). A run that measured itself replaces them
(``measured_need``)."""


def measured_need(jobs: list[dict[str, Any]] | None, model_id: str, method: str, framework: str,
                  max_tokens: int | None = None) -> dict[str, Any] | None:
    """What a run of this model, method and loop measured of itself in this project (a smoke run or a job's steps:
    the job's ``runtime.peak_memory_gb`` and micro-batch): ``{trainer_gb, gpu, job_id, peak_gb, device_batch}`` for
    the newest one that trained at least as long a sequence, or None. The peak is scaled to one sequence a step
    (``train_memory`` sizes for a micro-batch of one): the model's weights stay, the rest divides by the micro-batch
    it ran with. Only for SFT: a sampling run's peak includes the share of the GPU vLLM reserved, which is set by
    the GPU, not by the run."""
    if method != "sft" or not jobs:
        return None
    want = int(max_tokens or 16384)
    for j in sorted(jobs, key=lambda j: str(j.get("created_at") or ""), reverse=True):
        spec = j.get("spec") or {}
        rt = j.get("runtime") or {}
        peak = rt.get("peak_memory_gb")
        if not isinstance(peak, (int, float)) or peak <= 0 or spec.get("base_model") != model_id:
            continue
        if str(spec.get("method") or "sft") != method:
            continue
        fw = str(j.get("framework") or spec.get("framework") or "own")
        if fw != framework:
            continue
        if int(spec.get("max_tokens") or 16384) < want:
            continue
        db = (rt.get("settings") or {}).get("device_batch")
        db = int(db) if isinstance(db, (int, float)) and db >= 1 else 1
        fixed = model_memory(model_id)["weights_gb"] * 1.05
        one = fixed + max(0.0, float(peak) - fixed) / db
        return {"trainer_gb": round(one * 1.1 + CUDA_GB, 2), "gpu": gpu_key(rt.get("device") or j.get("device")),
                "job_id": j.get("job_id"), "peak_gb": float(peak), "device_batch": db}
    return None


def train_memory(model_id: str, method: str = "sft", teacher: str | None = None, max_tokens: int | None = None,
                 seq_tokens: int | None = None, sampler_share: float | None = None, framework: str = "own",
                 measured: dict[str, Any] | None = None, rollouts: str | None = None) -> dict[str, Any]:
    """GB a LoRA run needs on one GPU: ``trainer_gb`` (bf16 weights, the adapter and its optimizer, activations with
    checkpointing and the logits for the longest trained sequence, a distillation teacher's weights) and, for the
    sampling methods, ``sampler_gb`` (vLLM's weights and KV cache for one ``max_tokens`` sequence), which must fit
    in its ``sampler_share`` of the GPU (``defaults.sampler_share``). Distillation on fixed ``rollouts`` (the own
    loop's default) is ``staged``: the sampler, the teacher and the training each have the GPU in turn, so it needs
    the largest of them, not their sum. The longest trained sequence:
    ``max_tokens`` for SFT; for the sampling methods a prompt and its sampled answer (``seq_tokens``, else at most
    4096). ``framework``: the loop that trains, whose activation and logit memory differ (``FRAMEWORK_MEMORY``);
    ``measured``: what a run of it measured in this project (``measured_need``), which replaces the trainer's rule
    of thumb (``basis`` says which was used)."""
    m = model_memory(model_id)
    tokens = int(max_tokens or 16384)
    trained = tokens if method == "sft" else min(tokens, int(seq_tokens or 4096))
    share = FRAMEWORK_MEMORY.get(framework, {})
    act = trained * (LOGIT_BYTES * share.get("logits", 1.0) + ACT_PER_B * m["params_b"] * share.get("activations", 1.0)
                     ) / 1e9
    trainer = m["weights_gb"] * 1.1 + act + CUDA_GB
    basis = "rule of thumb for " + (framework if framework in FRAMEWORK_MEMORY else "OpenTrain's loop")
    if measured and measured.get("trainer_gb"):
        trainer = float(measured["trainer_gb"])
        basis = (f"measured: peak {measured['peak_gb']} GB at micro-batch {measured['device_batch']} on "
                 f"{measured.get('gpu') or 'its GPU'} (job {measured.get('job_id')})")
    out = {"trainer_gb": trainer, "sampler_gb": 0.0, "sampler_share": 0.0, "assumed": list(m["assumed"]),
           "basis": basis}
    from opentrain.recipes import defaults

    how = rollouts or (defaults.OPD_LOOP["rollouts"] if framework == "own" else "fresh")
    staged = method == "opd" and how == "fixed"
    if method == "opd" and teacher:
        t = model_memory(teacher)
        scoring = t["weights_gb"] * 1.05 + trained * LOGIT_BYTES / 2 / 1e9  # its forward's logits, no grad
        # staged: the resting sampler keeps about a CUDA context
        out["trainer_gb"] = max(trainer, scoring + CUDA_GB) + CUDA_GB if staged else trainer + scoring
        out["assumed"] += [f"teacher {a}" for a in t["assumed"]]
    if staged:
        out.update(staged=True, weights_gb=m["weights_gb"] * 1.1)
    if method != "sft":
        share = sampler_share or defaults.sampler_share(method, how)
        out.update(sampler_gb=m["weights_gb"] + m["kv_per_token"] * tokens / 1e9 + 0.5, sampler_share=share)
    return out


def needed_gb(need: dict[str, Any]) -> float:
    """The GB a run needs at once: its trainer beside its sampler, or a staged run's largest stage."""
    if need.get("staged"):
        return max(need["trainer_gb"], need["sampler_gb"] + need["weights_gb"])
    return need["trainer_gb"] + need["sampler_gb"]


def train_fits(gpu: str, need: dict[str, Any]) -> bool:
    """Whether one ``gpu`` holds a run that needs ``need`` (``train_memory``)."""
    mem = MEMORY_GB.get(gpu_key(gpu) or "", 0) * 0.95
    share = need["sampler_share"]
    if need.get("staged"):  # each stage alone; the student's weights stay loaded while it samples
        return (need["trainer_gb"] <= mem and need["sampler_gb"] <= mem * share
                and need["weights_gb"] <= mem * (1 - share))
    return need["trainer_gb"] <= mem * (1 - share) and need["sampler_gb"] <= mem * share


SERVE_UTIL = 0.9
"""The share of GPU memory vLLM takes (its default ``gpu_memory_utilization``)."""


def serve_memory(model_id: str, context: int) -> dict[str, Any]:
    """GB serving a model takes: its weights, the KV cache for one ``context``-token sequence (vLLM will not start
    without it) and ``CUDA_GB`` for activations and CUDA graphs; ``assumed`` as ``model_memory`` says."""
    m = model_memory(model_id)
    kv = m["kv_per_token"] * int(context) / 1e9
    return {"weights_gb": m["weights_gb"], "kv_gb": kv, "need_gb": m["weights_gb"] + kv + CUDA_GB,
            "context": int(context), "assumed": m["assumed"],
            **({"unknown_because": m["unknown_because"]} if m.get("unknown_because") else {})}


def serve_fits(gpu: str, count: int, need: dict[str, Any]) -> bool:
    """Whether ``count`` of ``gpu`` hold ``need`` (``serve_memory``) with vLLM's tensor parallelism: the weights
    and KV cache split between them, each keeping its own CUDA overhead."""
    mem = MEMORY_GB.get(gpu_key(gpu) or "", 0) * SERVE_UTIL
    return (need["weights_gb"] + need["kv_gb"]) / count + CUDA_GB <= mem


STARTUP_MIN = 3
"""Minutes to get a GPU and load the model (queue plus cold start), the same for every GPU: nothing has measured
it per GPU, so it never decides between them; it only pads the budget figure."""


def options(gpus: list[str], seconds: float, *, rate: Any, ref: str | None = None,
            measured: dict[str, tuple[float, str]] | None = None, setup_s: float = 0.0,
            basis: str | None = None) -> list[dict[str, Any]]:
    """For each GPU in ``gpus`` (the ones that hold the run): ``{gpu, usd_per_hour, peak_tflops, measured,
    minutes, usd, startup_min, basis, dominated}``, in the module's order.

    ``measured``: run seconds measured on that very GPU, with what measured them: ``minutes``/``usd`` are then
    that run time plus ``setup_s`` and ``STARTUP_MIN``, priced at the GPU's rate. Any other GPU is not measured:
    from ``seconds`` (the run's estimated time on ``ref``, an L40S unless given) and the ratio of published peaks,
    ``minutes_low``/``usd_low`` is the best case and ``minutes``/``usd`` the worst (for a GPU with a higher peak than
    ``ref``: full speed-up vs none; with a lower peak: none vs the full slow-down). ``dominated``: only among measured GPUs, another one measured at least as fast and as cheap."""
    ref = gpu_key(ref) or "L40S"
    out = []
    for g in gpus:
        k = gpu_key(g.split(":")[0]) or g
        peak = PEAK_TFLOPS.get(k)
        fixed = setup_s + STARTUP_MIN * 60
        if g in (measured or {}):
            lo_s = hi_s = measured[g][0]
            said, seen = measured[g][1], True
        else:
            ratio = (PEAK_TFLOPS.get(ref) or 0) / peak if peak and PEAK_TFLOPS.get(ref) else 1.0
            lo_s, hi_s = sorted((seconds, seconds * ratio))
            said = (f"not measured: from {basis or f'the trainer throughput rule of thumb on {ref}'}"
                    + (", between the published-peak speed ratio and none" if k != ref else ""))
            seen = False
        out.append({"gpu": g, "usd_per_hour": round(rate(g) * 3600, 2), "peak_tflops": peak, "measured": seen,
                    "minutes": round((hi_s + fixed) / 60, 1), "usd": round((hi_s + fixed) * rate(g), 2),
                    "minutes_low": round((lo_s + fixed) / 60, 1), "usd_low": round((lo_s + fixed) * rate(g), 2),
                    "startup_min": STARTUP_MIN, "basis": said})
    for o in out:
        o["dominated"] = o["measured"] and any(
            x is not o and x["measured"] and x["minutes"] <= o["minutes"] and x["usd"] <= o["usd"]
            and (x["minutes"] < o["minutes"] or x["usd"] < o["usd"]) for x in out)
    if sum(o["measured"] for o in out) < 2:
        return sorted(out, key=lambda o: peak_order(o["gpu"]))
    return sorted(out, key=lambda o: (not o["measured"], o["dominated"],
                                      (o["usd"] * o["minutes"], 0.0) if o["measured"] else peak_order(o["gpu"])))


def tradeoffs(opts: list[dict[str, Any]]) -> str:
    """Against the first option, each other measured GPU's measured difference ("L40S: $1.10 less, 42 min
    longer"). Empty unless the first and another are measured: a GPU nothing measured has no time to compare."""
    first = opts[0] if opts else None
    if not first or not first["measured"]:
        return ""
    out = []
    for o in opts[1:]:
        if not o["measured"]:
            continue
        dusd, dmin = o["usd"] - first["usd"], o["minutes"] - first["minutes"]
        out.append(f"{o['gpu']}: ${abs(dusd):.2f} {'more' if dusd > 0 else 'less'}, "
                   f"{abs(dmin):.0f} min {'longer' if dmin > 0 else 'shorter'}")
    return "; ".join(out)


def table(opts: list[dict[str, Any]]) -> str:
    """The options as one line each: measured minutes and $, or not measured with the GPU's $/h and peak."""
    def row(o: dict[str, Any]) -> str:
        if o["measured"]:
            return (f"{o['gpu']} ~{o['minutes']:.0f} min ${o['usd']:.2f} (measured"
                    + ("; slower and dearer than another measured GPU" if o["dominated"] else "") + ")")
        span = (f"~{o['minutes']:.0f} min ${o['usd']:.2f}" if o["minutes_low"] == o["minutes"] else
                f"~{o['minutes_low']:.0f}-{o['minutes']:.0f} min ${o['usd_low']:.2f}-{o['usd']:.2f}")
        return (f"{o['gpu']} ${o['usd_per_hour']:.2f}/h, peak {o['peak_tflops'] or '?'} TFLOPS: {span} "
                "(not measured)")
    return "; ".join(row(o) for o in opts)


def peak_order(gpu: str) -> tuple[float, float]:
    """Sort key for GPUs nothing measured: published peak compute, highest first; equal peaks (H200 and H100,
    the two A100s) by memory, larger first. ``gpu`` may carry a count (``H100:4``)."""
    k = gpu_key(str(gpu).split(":")[0]) or ""
    return (-(PEAK_TFLOPS.get(k) or 0), -(MEMORY_GB.get(k) or 0))


def by_peak(gpus: list[str]) -> list[str]:
    """``gpus`` in ``peak_order``."""
    return sorted(gpus, key=peak_order)


def gpu_key(name: str | None) -> str | None:
    """``NVIDIA H100 80GB HBM3`` or ``A100-SXM4-80GB`` as the name in ``PEAK_TFLOPS`` (``H100``, ``A100-80GB``)."""
    if not name:
        return None
    n = name.upper().replace(" ", "-")
    if "A100" in n:
        return "A100-40GB" if "40GB" in n else "A100-80GB"
    flat = n.replace("-", "")
    return next((k for k in sorted(PEAK_TFLOPS, key=len, reverse=True) if k.upper().replace("-", "") in flat), None)
