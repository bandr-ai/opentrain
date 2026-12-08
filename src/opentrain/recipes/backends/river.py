"""River (River AI): LoRA training through the River API, like Tinker's: the loop runs on this machine, each
forward-backward, optimizer step and sample on River's GPUs.

SFT, and rejection sampling, on-policy distillation and RL (the shared recipes in ``backends/algorithm.py``),
run by a detached worker (``python -m opentrain.recipes.backends.river_worker <job.json>``, see ``river_worker``) that
writes progress and accrued cost into the job file after every step and stops at the next step when the
cancel flag appears. It finishes by saving the adapter for inference (``mode="inference"``); that
``river://<run-id>/sampler_weights/<name>`` path is the checkpoint, served as the ``model`` of River's
OpenAI-compatible API, so there is no deploy step.

The API key is read from ``RIVER_API_KEY`` and handed to ``river_client.Client``; OpenTrain never writes it.

Docs relied on (read 2026-12-03), and the source of ``river-client`` 0.24.0 from PyPI:

* Quickstart and API basics: https://docs.river.ai/quickstart.md , https://docs.river.ai/guides/api-basics.md
  (``Client(api_key=...)`` -> ``client.session(**tags)`` -> ``session.create_model(base_model, lora=LoraConfig(rank))``)
* Python API: https://docs.river.ai/python-api.md (``Model.forward_backward(data, loss_fn)``,
  ``Model.optim_step(lr, beta1, beta2, grad_clip_norm)``, ``Model.sample(prompt_token_ids=..., num_samples)``
  from the in-memory weights with per-token logprobs, ``Session.sample(base_model=..., return_prompt_logprobs)``,
  ``Model.save_weights(name, mode="inference")``)
* Losses: https://docs.river.ai/guides/losses.md (``cross_entropy``: ``input_ids`` + ``weights``;
  ``importance_sampling``: ``input_ids`` + ``old_logprobs`` + ``advantages``). Per-token fields are "pre-shift":
  position ``i`` scores the prediction of token ``i+1`` (``renderers/base.py`` ``TrainingExample.to_dict``,
  ``rl/trajectory.py``), so they are as long as ``input_ids`` with the last position 0.
* SFT: https://docs.river.ai/guides/sft.md (``get_renderer(base_model)``, ``build_training_example``)
* Checkpoints: https://docs.river.ai/guides/checkpoints.md (no download call in the SDK: the console's
  "Download HF export script" writes a PEFT adapter)
* Inference: https://docs.river.ai/guides/inference.md (``https://api.river.ai/v1``,
  ``model="river://<run-id>/sampler_weights/<name>"``)
* Prices: https://console.river.ai/api/public/pricing ("training_and_sampling": USD per million tokens)

Unit-tested against a fake ``river_client``; not yet run against a real River key.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from opentrain.kernel.plugs import JobStatus, TrainSpec
from opentrain.recipes.backends import JobStore, check, missing_modules
from opentrain.recipes.backends.tinker import CHARS_PER_TOKEN, loop_tokens, read_examples

WORKER = "opentrain.recipes.backends.river_worker"
OPENAI_BASE = "https://api.river.ai/v1"
"""River's OpenAI-compatible endpoint; the model name is the ``river://`` inference checkpoint."""
KEY_ENV = "RIVER_API_KEY"
CONSOLE = "https://console.river.ai"
PRICING_URL = "https://console.river.ai/api/public/pricing"

PRICES_AS_OF = "2026-12-03"
# From PRICING_URL ("training_and_sampling"), as of PRICES_AS_OF. USD per million tokens: training, and sampling
# input (prefill) and output. A model not listed needs extra usd_per_mtok*; we never guess a price.
PRICES: dict[str, tuple[float, float, float]] = {  # model: (train, prefill, sample)
    "Qwen/Qwen3.5-9B": (1.46, 0.66, 1.99),
    "Qwen/Qwen3.5-122B-A10B-FP8": (4.0, 1.0, 3.0),
    "Qwen/Qwen3.5-397B-A17B-FP8": (10.0, 3.32, 8.3),
    "Qwen/Qwen3.6-35B-A3B-FP8": (1.0, 0.33, 0.82),
    "Qwen/Qwen3.8-27B-FP8": (4.1, 1.8, 5.5),
    "Qwen/Qwen3.8-Flash-Next-FP8": (8.0, 0.8, 2.0),
    "deepseek-ai/DeepSeek-V4-Flash-0731": (8.0, 1.5, 3.0),
    "deepseek-ai/DeepSeek-V4.1-Flash": (4.98, 0.6, 3.0),
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": (4.98, 0.6, 3.0),
    "meta-models/Muse-Spark-Open-816B-A42B-NVFP4": (14.0, 3.5, 10.0),
    "nvidia/GLM-5.2-NVFP4": (4.4, 1.46, 3.67),
    "nvidia/GLM-5.2-NVFP4-262K": (15.41, 5.14, 12.84),
    "nvidia/GLM-5.3-NVFP4": (14.0, 3.5, 10.0),
    "nvidia/Kimi-K2.6-NVFP4": (3.67, 1.22, 3.06),
    "nvidia/Kimi-K2.6-NVFP4-262K": (12.84, 4.28, 10.7),
    "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4": (1.0, 0.3, 0.8),
    "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4": (2.0, 1.5, 2.0),
    "ricursiveAI/Ripple-65B-Preview-NVFP4": (2.0, 1.0, 3.0),
    "zai-org/GLM-5.3-Flash": (5.02, 0.76, 1.9),
}


def _price(model: str, extra: dict, key: str, slot: int, what: str) -> float:
    if key in extra:
        return float(extra[key])
    if model in PRICES:
        return PRICES[model][slot]
    raise ValueError(f"no River {what} price on file for {model!r}. Look it up at {PRICING_URL} and pass it as "
                     f"extra {key}, so the budget can be reserved.")


def price_per_mtok(spec: TrainSpec) -> float:
    return _price(spec.base_model, spec.extra, "usd_per_mtok", 0, "training")


def loop_prices(spec: TrainSpec) -> dict[str, float]:
    """USD per million tokens for a sampling method: train, prefill and sample on the student, prefill on the
    OPD teacher (scored as a sampling request's input)."""
    out = {"train": price_per_mtok(spec),
           "prefill": _price(spec.base_model, spec.extra, "usd_per_mtok_prefill", 1, "sampling input"),
           "sample": _price(spec.base_model, spec.extra, "usd_per_mtok_sample", 2, "sampling output")}
    if spec.method == "opd":
        teacher = spec.extra.get("teacher")
        if not teacher:
            raise ValueError("opd needs a teacher model (extra.teacher), of the same tokenizer as the student")
        out["teacher_prefill"] = _price(teacher, spec.extra, "usd_per_mtok_teacher", 1, "sampling input (teacher)")
    return out


class RiverBackend:
    name = "river"

    def __init__(self, state: Path):
        self.store = JobStore(state)

    def available(self) -> tuple[bool, str]:
        if missing_modules("river_client"):
            if sys.version_info < (3, 12):
                return False, "the River client needs Python 3.12 or newer (this is " \
                              f"{sys.version_info.major}.{sys.version_info.minor})"
            return False, "the River client is not installed: pip install 'opentrain-cli[river]'"
        if not os.environ.get(KEY_ENV):
            return False, f"set {KEY_ENV} (create a key at {CONSOLE}, API Keys)"
        return True, f"ready (river-client, key from {KEY_ENV})"

    def estimate(self, spec: TrainSpec) -> float:
        check("river", spec)
        if spec.method != "sft":
            rows = read_examples(spec.data)
            chars = sum(len(json.dumps(r["messages"][:-1] if r["messages"][-1].get("role") == "assistant"
                                       else r["messages"])) for r in rows)
            tokens = loop_tokens(spec, int(chars / CHARS_PER_TOKEN) + len(rows), len(rows))
            prices = loop_prices(spec)
            return round(sum(tokens[k] * prices.get(k, 0.0) for k in tokens) / 1e6, 6)
        price = price_per_mtok(spec)
        tokens = sum(min(int(len(line) / CHARS_PER_TOKEN) + 1, spec.max_tokens)
                     for line in Path(spec.data).read_text().splitlines() if line.strip())
        return round(tokens * spec.epochs * price / 1e6, 6)

    def launch(self, spec: TrainSpec) -> str:
        check("river", spec)
        ok, why = self.available()
        if not ok:
            raise RuntimeError(f"river backend unavailable: {why}")
        if not Path(spec.data).is_file():
            raise FileNotFoundError(f"training data {spec.data} does not exist")
        price = price_per_mtok(spec)
        prices = loop_prices(spec) if spec.method != "sft" else None
        job = self.store.new(self.name, spec, usd_per_mtok=price, **({"prices": prices} if prices else {}),
                             detail=f"starting worker; cost from tokens x ${price}/Mtok (prices {PRICES_AS_OF})")
        self.store.spawn(WORKER, job["job_id"])
        return job["job_id"]

    def status(self, job_id: str) -> JobStatus:
        return self.store.status(job_id)

    def cancel(self, job_id: str) -> None:
        self.store.request_cancel(job_id)
