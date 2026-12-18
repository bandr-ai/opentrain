"""Which GPU to train and serve on: one that holds the model (``fits``), then the one that finishes soonest.

Memory first: a GPU the run does not fit on fails after its cold start, whatever it costs. Among the GPUs that hold
it, the order is time to finish, start-up included, and each is priced: a GPU that costs twice as much per hour
and trains three times as fast is sooner and cheaper. For each GPU the trainer offers, this works out minutes and
dollars to finish the run: from a smoke run's measured seconds per step when there is one, else from an earlier
run's measured pace or the trainer's own throughput estimate. All of it is an estimate and says so; the speeds
between GPUs are rules of thumb for LoRA on one GPU, the start-up minutes a typical wait for a free GPU plus loading
the model, the memory a rule of thumb from the model's size and shape as the Hub gives them (``models.resolve``).
"""

from __future__ import annotations

from typing import Any

SPEED = {"L4": 0.45, "A10": 0.55, "L40S": 1.0, "A100-80GB": 1.35, "H100": 2.1, "H200": 2.4, "B200": 3.3}
"""Training speed relative to an L40S (rules of thumb)."""

PEAK_TFLOPS = {"T4": 65, "L4": 121, "A10": 125, "A100-40GB": 312, "A100-80GB": 312, "L40S": 362, "H100": 989,
               "H200": 989, "B200": 2250}
"""Vendor peak dense bf16 (fp16 for the T4) tensor throughput, TFLOPS: the ceiling a run's use of the GPU is read
against (``utilization``). Approximate; what matters is the order of magnitude."""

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


MEMORY_GB = {"T4": 16, "L4": 24, "A10": 24, "L40S": 48, "A100-40GB": 40, "A100-80GB": 80, "H100": 80, "H200": 141,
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
    """What a model holds in GPU memory: ``weights_gb`` (as the Hub's safetensors give it, else 2 bytes a parameter),
    ``kv_per_token`` (bytes, from its layers, KV heads and head size, else ``KV_PER_B``) and ``assumed`` (what was
    not known, in words: "size unknown, assumed 8B")."""
    from opentrain.recipes.models import cached, get, size_b

    base = model_id.split(":")[0]
    p, assumed = size_b(base), []
    if p is None:
        p = ASSUMED_B
        assumed.append(f"size unknown, assumed {ASSUMED_B:g}B")
    seen = {} if get(base) else (cached(base) or {})
    weights = seen.get("weights_gb") or p * 2
    shape = [seen.get(k) for k in ("layers", "kv_heads", "head_dim")]
    kv = (2 * shape[0] * shape[1] * shape[2] * 2 if all(isinstance(x, int) and x > 0 for x in shape)
          else KV_PER_B * p if p <= 8 else KV_PER_B * 8 * (p / 8) ** 0.5)
    return {"params_b": p, "weights_gb": float(weights), "kv_per_token": float(kv), "assumed": assumed}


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
                 measured: dict[str, Any] | None = None) -> dict[str, Any]:
    """GB a LoRA run needs on one GPU: ``trainer_gb`` (bf16 weights, the adapter and its optimizer, activations with
    checkpointing and the logits for the longest trained sequence, a distillation teacher's weights) and, for the
    sampling methods, ``sampler_gb`` (vLLM's weights and KV cache for one ``max_tokens`` sequence), which must fit
    in its ``sampler_share`` of the GPU (``gpu_train``: 0.3, 0.25 for distillation). The longest trained sequence:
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
    if method == "opd" and teacher:
        t = model_memory(teacher)
        out["trainer_gb"] += t["weights_gb"] * 1.05 + trained * LOGIT_BYTES / 2 / 1e9  # its forward's logits, no grad
        out["assumed"] += [f"teacher {a}" for a in t["assumed"]]
    if method != "sft":
        share = sampler_share or (0.25 if method == "opd" else 0.3)
        out.update(sampler_gb=m["weights_gb"] + m["kv_per_token"] * tokens / 1e9 + 0.5, sampler_share=share)
    return out


def train_fits(gpu: str, need: dict[str, Any]) -> bool:
    """Whether one ``gpu`` holds a run that needs ``need`` (``train_memory``)."""
    mem = MEMORY_GB.get(gpu_key(gpu) or "", 0) * 0.95
    share = need["sampler_share"]
    return need["trainer_gb"] <= mem * (1 - share) and need["sampler_gb"] <= mem * share


SERVE_UTIL = 0.9
"""The share of GPU memory vLLM takes (its default ``gpu_memory_utilization``)."""


def serve_memory(model_id: str, context: int) -> dict[str, Any]:
    """GB serving a model takes: its weights, the KV cache for one ``context``-token sequence (vLLM will not start
    without it) and ``CUDA_GB`` for activations and CUDA graphs; ``assumed`` as ``model_memory`` says."""
    m = model_memory(model_id)
    kv = m["kv_per_token"] * int(context) / 1e9
    return {"weights_gb": m["weights_gb"], "kv_gb": kv, "need_gb": m["weights_gb"] + kv + CUDA_GB,
            "context": int(context), "assumed": m["assumed"]}


def serve_fits(gpu: str, count: int, need: dict[str, Any]) -> bool:
    """Whether ``count`` of ``gpu`` hold ``need`` (``serve_memory``) with vLLM's tensor parallelism: the weights
    and KV cache split between them, each keeping its own CUDA overhead."""
    mem = MEMORY_GB.get(gpu_key(gpu) or "", 0) * SERVE_UTIL
    return (need["weights_gb"] + need["kv_gb"]) / count + CUDA_GB <= mem


STARTUP_MIN = {"L4": 2, "A10": 2, "L40S": 2, "A100-80GB": 3, "H100": 3, "H200": 5, "B200": 8}
"""Typical minutes to get the GPU and load the model (queue plus cold start); rarer GPUs wait longer."""

LONG_RUN_MIN = 30
"""Runs longer than this get a cheapest and a fastest option in the plan, for the person to pick."""


def options(base_model: str, method: str, seconds: float, *, measured_on: str | None = None,
            sec_per_step: float | None = None, steps: int | None = None, teacher: str | None = None,
            gpus: list[str] | None = None, setup_s: float = 0.0, basis: str | None = None) -> list[dict[str, Any]]:
    """For each GPU Modal offers this run: ``{gpu, minutes, usd, startup_min, basis}``, soonest to finish first
    (never cheapest first: every option shows its price).

    ``seconds``: the trainer's estimate of the run's steps on an L40S (its rules of thumb are for one), or on
    ``measured_on`` when an earlier run measured the pace there; ``setup_s``: loading before the first step, the
    same on every GPU. With a smoke run's ``sec_per_step`` on ``measured_on`` and the run's ``steps``, the
    measurement replaces the estimate. ``gpus``: the job's own list (else the trainer's)."""
    from opentrain.recipes.backends.modal_backend import loop_gpu, rate, train_gpu

    gpus = gpus or (train_gpu(base_model) if method == "sft" else loop_gpu(base_model, method, teacher))
    base = gpu_key(measured_on) or "L40S"
    if sec_per_step and steps:
        run_s, basis = sec_per_step * steps, f"measured {sec_per_step} s/step on {base}"
    else:
        run_s, basis = seconds, basis or "the trainer's throughput estimate"
    out = []
    for g in gpus:
        s = run_s * SPEED.get(base, 1.0) / SPEED.get(g, 1.0) + setup_s + STARTUP_MIN.get(g, 3) * 60
        out.append({"gpu": g, "minutes": round(s / 60, 1), "usd": round(s * rate(g), 2),
                    "startup_min": STARTUP_MIN.get(g, 3), "basis": basis})
    return sorted(out, key=lambda o: (o["minutes"], o["usd"]))


def gpu_key(name: str | None) -> str | None:
    """``NVIDIA H100 80GB HBM3`` or ``A100-SXM4-80GB`` as the name in ``SPEED`` (``H100``, ``A100-80GB``)."""
    if not name:
        return None
    n = name.upper().replace(" ", "-")
    if "A100" in n:
        return "A100-80GB"
    return next((k for k in sorted(SPEED, key=len, reverse=True) if k.upper() in n), None)


def order(opts: list[dict[str, Any]], max_minutes: float | None = None) -> list[dict[str, Any]]:
    """The options in the order a run tries them: with the person's time (``max_minutes``), the ones that finish
    within it cheapest first, then the rest soonest first; without one, soonest to finish first."""
    soonest = sorted(opts, key=lambda o: (o["minutes"], o["usd"]))
    if not max_minutes:
        return soonest
    fits = sorted((o for o in opts if o["minutes"] <= float(max_minutes)), key=lambda o: (o["usd"], o["minutes"]))
    return fits + [o for o in soonest if o not in fits]


def pick(opts: list[dict[str, Any]], max_minutes: float | None = None) -> dict[str, Any] | None:
    """The GPU a run starts on unless the agent names one with ``gpu=``: the cheapest that finishes within the
    person's time (``max_minutes``) when they gave one, else (or when none does) the one that finishes soonest."""
    ranked = order(opts, max_minutes)
    return ranked[0] if ranked else None


def preflight(opts: list[dict[str, Any]]) -> str | None:
    """A line for the plan step's pre-flight note when the run is long enough for the choice to matter."""
    if not opts:
        return None
    cheap, fast = min(opts, key=lambda o: (o["usd"], o["minutes"])), min(opts, key=lambda o: o["minutes"])
    if fast["minutes"] <= LONG_RUN_MIN and cheap["minutes"] <= LONG_RUN_MIN:
        return None
    line = f"fastest {fast['gpu']}: ~{fast['minutes']:.0f} min, ${fast['usd']:.2f}"
    if fast["gpu"] != cheap["gpu"]:
        line += f"; cheapest {cheap['gpu']}: ~{cheap['minutes']:.0f} min, ${cheap['usd']:.2f}"
    return line + f" (estimates, start-up included; {fast['basis']})"
