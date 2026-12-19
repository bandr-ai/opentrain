"""One eval's answers from an open model in one go: vLLM loaded once in a Modal container (``opentrain_modal``'s
``generate``), every row sent through ``LLM.chat``, the answers sent back in parts as they are done.

Shipped into the eval image as it stands, so it imports only the standard library at the top (vLLM inside
``run``). Nothing here sees a reference answer or a grader: rows go in as chat messages and answers come out;
grading happens where the eval runs, as it does for answers from a server.

``spec`` (built by ``evals.datasets``): ``base`` (Hugging Face id), ``adapter`` (None, ``{"path": ...}`` on the
mounted volume or ``{"hf": repo}``, with ``rank``), ``max_tokens``, ``max_model_len``, ``chat_template_kwargs``
(the thinking switch, as the server is sent it) and ``chunk`` (rows per part).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from typing import Any

LORA_RANKS = (8, 16, 32, 64, 128, 256, 512)  # what vLLM accepts as --max-lora-rank (``models.LORA_RANKS``)


def llm_kwargs(spec: dict[str, Any]) -> dict[str, Any]:
    """How the model is loaded: as the server loads it (``models.serve_command``: its context, vLLM's
    generation defaults), with room for the one adapter."""
    out: dict[str, Any] = {"model": spec["base"], "max_model_len": int(spec["max_model_len"]),
                           "generation_config": "vllm", "seed": 0}
    if int(spec.get("tensor_parallel") or 1) > 1:  # a model one GPU does not hold (``modal_backend.serve_fit``)
        out["tensor_parallel_size"] = int(spec["tensor_parallel"])
    if spec.get("adapter"):
        top = int(spec["adapter"].get("rank") or 32)
        out.update(enable_lora=True, max_loras=1, max_lora_rank=next((r for r in LORA_RANKS if r >= top), LORA_RANKS[-1]))
    return out


def sampling_kwargs(spec: dict[str, Any]) -> dict[str, Any]:
    """Up to the dataset's ``max_tokens``, decoded as every eval request asks a server: greedy, or the dataset's
    sampling (``spec["sampling"]``: ``models.sampling_for``'s, with its seed)."""
    out = {**(spec.get("sampling") or {"temperature": 0.0}), "max_tokens": int(spec["max_tokens"])}
    if spec.get("stop_token_ids"):  # the template's turn end, for a base model whose tokenizer ends only text
        out["stop_token_ids"] = list(spec["stop_token_ids"])
    return out


def chat_kwargs(spec: dict[str, Any]) -> dict[str, Any]:
    return {"chat_template_kwargs": spec["chat_template_kwargs"]} if spec.get("chat_template_kwargs") else {}


def parts(n: int, size: int) -> list[tuple[int, int]]:
    """``(start, end)`` of each part of ``n`` rows, ``size`` at a time."""
    size = max(1, int(size))
    return [(i, min(n, i + size)) for i in range(0, n, size)]


def answer_of(out: Any) -> dict[str, Any]:
    """What goes back for one row: the text and its token counts (a vLLM ``RequestOutput``)."""
    c = out.outputs[0]
    return {"text": c.text, "input_tokens": len(out.prompt_token_ids or []), "output_tokens": len(c.token_ids or []),
            "finish": c.finish_reason}


def adapter_path(spec: dict[str, Any], download: Callable[[str], str] | None = None) -> str | None:
    """Where the adapter is in the container: its path on the volume, or a Hugging Face repo downloaded once
    into the mounted cache."""
    a = spec.get("adapter")
    if not a:
        return None
    if a.get("path"):
        return a["path"]
    if download is None:
        from huggingface_hub import snapshot_download as download
    return download(a["hf"])


def run(spec: dict[str, Any], conversations: list[list[dict[str, str]]], *, vllm: Any = None,
        download: Callable[[str], str] | None = None) -> Iterator[dict[str, Any]]:
    """Events: ``loaded`` (the model is up), one ``rows`` per part (``start`` and its ``answers`` in order,
    ``seconds`` the part took), then ``done``; ``error`` instead when something fails. ``vllm`` and
    ``download`` are for tests."""
    t0 = time.time()
    try:
        if vllm is None:
            import vllm
        path = adapter_path(spec, download)
        lora = None
        if path:
            from_lora = getattr(vllm, "LoRARequest", None)
            if from_lora is None:
                from vllm.lora.request import LoRARequest as from_lora
            lora = from_lora("adapter", 1, path)
        llm = vllm.LLM(**llm_kwargs(spec))
        yield {"event": "loaded", "seconds": round(time.time() - t0, 1)}
        sp = vllm.SamplingParams(**sampling_kwargs(spec))
        for start, end in parts(len(conversations), spec.get("chunk") or 256):
            t = time.time()
            outs = llm.chat(conversations[start:end], sp, use_tqdm=False, lora_request=lora, **chat_kwargs(spec))
            yield {"event": "rows", "start": start, "answers": [answer_of(o) for o in outs],
                   "seconds": round(time.time() - t, 3)}
        yield {"event": "done", "seconds": round(time.time() - t0, 1)}
    except Exception as e:  # noqa: BLE001 - the caller fails the eval with it
        import traceback

        yield {"event": "error", "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-2000:]}
