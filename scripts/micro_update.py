"""One update from the first k completed base trials per training task in one Harbor job."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from opentrain.evals.harbor import read_job
from opentrain.evals.registry import Registry
from opentrain.evals.sample import trial_attempt
from opentrain.kernel.plugs import TrainSpec
from opentrain.recipes.backends.modal_backend import ModalBackend
from opentrain.recipes.backends.modal_rl import _wait, rows_for

BASE = "Qwen/Qwen3.5-4B"


def reward(passed, tokens, bonus):
    if not passed:
        return 0.0
    return 1.0 - bonus * min(tokens / 8192, 1.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("state", type=Path)
    ap.add_argument("job")
    ap.add_argument("--bonus", type=float, default=0.2)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--gpu", default="H100")
    ap.add_argument("--train", action="store_true")
    args = ap.parse_args()
    state = args.state.resolve()
    root = state / "tmp" / "harbor"
    job = (root / args.job).resolve()
    if job.parent != root or not 0 <= args.bonus < 1 or args.k < 2:
        raise ValueError("invalid job or reward settings")
    config = json.loads((job / "trials/config.json").read_text())
    if [a.get("model_name") for a in config["agents"]] != ["base"]:
        raise ValueError("this recipe only accepts a single base policy")
    groups = defaultdict(list)
    for t in read_job(job / "trials"):
        if not (state / "tasks" / t.task_id / "task.toml").is_file() or (state / "heldout" / t.task_id).exists():
            raise ValueError("expected training tasks only")
        if t.graded and (not t.passed or t.tokens_out or not args.bonus):
            groups[t.task_id].append(t)
    scored = []
    expected = {p.parent.name for p in (state / "tasks").glob("*/task.toml")}
    if set(groups) != expected:
        raise ValueError("missing trials for a training task")
    for name, group in groups.items():
        group.sort(key=lambda t: json.loads((t.trial_dir / "result.json").read_text())["started_at"])
        if len(group) < args.k:
            raise ValueError(f"only {len(group)} trials available for {name}")
        batch = group[:args.k]
        rewards = [reward(t.passed, t.tokens_out or 0, args.bonus) for t in batch]
        print(name, rewards)
        if max(rewards) - min(rewards) < 1e-5:
            continue
        for t, r in zip(batch, rewards):
            scored.append((trial_attempt(t, BASE, "docker"), r - sum(rewards) / len(rewards)))
    rows = rows_for(scored)
    if not rows:
        raise SystemExit("no signal")
    print(len(rows), "transcripts")
    if not args.train:
        return
    data = job / f"update-{args.k}-{args.bonus}.jsonl"
    data.write_text("".join(json.dumps(row) + "\n" for row in rows))
    backend = ModalBackend(state)
    spec = TrainSpec(base_model=BASE, data=data, method="sft", lora_rank=32, epochs=1, learning_rate=3e-5,
                     batch_size=len(rows), max_tokens=16384, name="micro-update", extra={"own_loop": True, "gpu": args.gpu})
    jid = backend.launch(spec)
    print("training", jid, flush=True)
    result = _wait(backend, jid, print)
    if result["state"] != "succeeded":
        raise SystemExit(result.get("error") or result["state"])
    v = Registry(state).add(run_id=None, base_model=BASE, backend="modal", checkpoint=f"modal://{jid}",
                            serving={"lora_rank": 32}, origin={"kind": "agent_rl", "k": args.k,
                            "bonus": args.bonus, "job": args.job})
    print(v.version, jid, result.get("cost_usd"))


if __name__ == "__main__":
    main()
