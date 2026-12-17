"""OpenTrain's reward for a researched framework's RL: the dataset's grader on the final answer, shaped by the
run's length penalty, exactly as OpenTrain's own loop scores it (``common.reward``).

``spec_run`` hands a framework this file as ``{reward}`` and the run's spec at ``OT_REWARD_SPEC``. Three ways in,
so any framework can use it:

* TRL-style (TRL, Unsloth, OpenRLHF's reward functions): ``from opentrain_reward import reward``;
  ``reward(prompts, completions, reference=[...]) -> list[float]``. Completions may be strings or chat messages;
  ``reference`` is the prompts file's column of that name.
* verl-style: ``compute_score(data_source, solution_str, ground_truth, extra_info=None) -> float``.
* Anything else: ``python opentrain_reward.py < samples.jsonl``, one ``{"prompt", "completion", "reference"}``
  object a line in, one score a line out.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))  # common, algorithm, graders beside it

_SCORE = None
_TOKENS = None


def _spec() -> dict[str, Any]:
    return json.loads(Path(os.environ.get("OT_REWARD_SPEC", "/tmp/ot/framework/spec.json")).read_text())


def _score():
    global _SCORE
    if _SCORE is None:
        import common

        _SCORE = common.reward(_spec())
    return _SCORE


def _tokens(text: str) -> int:
    """The answer's length in the model's tokens (what the length penalty is in), else about 4 characters each."""
    global _TOKENS
    if _TOKENS is None:
        try:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(_spec()["base_model"])
            _TOKENS = lambda t: len(tok(t, add_special_tokens=False)["input_ids"])  # noqa: E731
        except Exception:  # noqa: BLE001 - no tokenizer here: an estimate
            _TOKENS = lambda t: max(1, len(t) // 4)  # noqa: E731
    return _TOKENS(text)


def _text(x: Any) -> str:
    if isinstance(x, str):
        return x
    if isinstance(x, list):  # chat messages: the last assistant turn, or every turn's content
        said = [m.get("content") or "" for m in x if isinstance(m, dict) and m.get("role") == "assistant"]
        return str(said[-1] if said else "\n".join(str(m.get("content") or "") for m in x if isinstance(m, dict)))
    if isinstance(x, dict):
        return str(x.get("content") or "")
    return str(x)


def score(prompt: Any, completion: Any, reference: Any) -> float:
    answer = _text(completion)
    return float(_score()(_text(prompt), answer, _text(reference), _tokens(answer)))


def reward(prompts: list[Any] | None = None, completions: list[Any] | None = None, reference: list[Any] | None = None,
           **kw: Any) -> list[float]:
    completions = completions or []
    prompts = prompts or [""] * len(completions)
    refs = reference or kw.get("references") or kw.get("ground_truth") or kw.get("answer") or [""] * len(completions)
    return [score(p, c, r) for p, c, r in zip(prompts, completions, refs, strict=False)]


def compute_score(data_source: Any, solution_str: str, ground_truth: Any, extra_info: Any = None) -> float:
    return score("", solution_str, ground_truth)


if __name__ == "__main__":
    for line in sys.stdin:
        if line.strip():
            x = json.loads(line)
            print(score(x.get("prompt", ""), x.get("completion", ""), x.get("reference", "")), flush=True)
