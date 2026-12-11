"""Offline two-action coding gym. Run with a new output directory as the sole argument."""
import json
import operator
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

from opentrain.recipes.backends.gpu_train import Policy
from opentrain.recipes.backends.harbor_rl import advantages

BASE = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
OPS = (operator.add, operator.sub)


def run(out, seed):
    torch.manual_seed(seed)
    spec = dict(base_model=BASE, method="sft", learning_rate=0.01, lora_rank=4)
    p = Policy(spec, str(out), print)
    ids = [p.tok.encode(x, add_special_tokens=False) for x in ("+", "-")]
    assert all(len(x) == 1 for x in ids)
    actions = [x[0] for x in ids]

    # Complete the one missing operator in x _ 1. Supply the test outcome as context.
    def prompts(names):
        return [(p.tok.encode(f"assert {name}(2)=={2+sign}\ndef {name}(x): return x",
                              add_special_tokens=False), sign) for name in names for sign in (1, -1)]

    train = prompts(["f", "g"])
    test = prompts(["h", "w", "foo", "bar"])

    fresh = prompts(["delta", "adjust", "k", "jump", "move", "shift", "next_value", "offset"])

    @torch.no_grad()
    def probs(prompt):
        logits = p.model(input_ids=torch.tensor([prompt], device=p.device)).logits[0, -1, actions]
        return logits.float().softmax(0)

    def score(pool=test):
        return sum(int(probs(x).argmax()) == int(s < 0) for x, s in pool)

    before = score()
    fresh_before = score(fresh)
    interim = None
    mixed = []
    for step in range(60):
        attempts = []
        for i, (x, sign) in enumerate(train):
            for a in torch.multinomial(probs(x), 4, replacement=True).tolist():
                passed = all(OPS[a](v, 1) == v + sign for v in (-5, 0, 7))
                attempts.append(SimpleNamespace(task_id=i, passed=passed, error=None, seq=(x, ids[a])))
        rows, counts = advantages(attempts)
        mixed.append(counts["tasks"] - counts["flat_tasks"])
        if rows:
            p.step([r.seq for r, _ in rows], [adv for _, adv in rows])
        if step == 19:
            interim = score()
    p.save()
    after = score()
    updates = p.done
    p = Policy(spec, str(out), print)
    p.restore(str(out))
    assert score() == after
    return dict(seed=seed, before=before, at20=interim, after=after, total=len(test), fresh_before=fresh_before, fresh_after=score(fresh), fresh_total=len(fresh), mixed=sum(mixed), updates=updates)


if __name__ == "__main__":
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    root.mkdir()
    results = [run(root / str(seed), seed) for seed in range(5)]
    (root / "results.json").write_text(json.dumps(results, indent=2))
    print(results)
