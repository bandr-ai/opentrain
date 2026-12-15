"""Score an isolated validation folder with the same pi/Harbor runtime sample_run uses."""
import json
import sys
from pathlib import Path

from opentrain.evals import harbor
from opentrain.evals.sample import container_url
from opentrain.recipes.backends import modal_backend as mb


def score(state: Path, adapter: str | None):
    base = "Qwen/Qwen3.5-4B"
    folders = sorted(p.parent for p in (state / "validation").glob("*/task.toml"))
    assert folders and not any((state / "tasks" / f.name).exists() for f in folders)
    ep = mb.endpoint(base, adapter=adapter, rank=32, gpu=mb.serve_gpu(base, None))
    mb.wait_ready(ep)
    name = adapter or "base"
    work = state / "validation-runs" / name
    work.mkdir(parents=True, exist_ok=True)
    print("Scoring", ep.model, len(folders), flush=True)
    result = harbor.run(folders, agent="pi", env="docker", work=work, model=ep.model,
                        base_url=container_url(ep.base_url, "docker"), api_key_env=ep.api_key_env,
                        attempts=1, concurrent=2, agent_kwargs=harbor.model_context(state, ep.model, base),
                        sealed=True)
    rows = [dict(task=t.task_id, passed=t.passed if t.graded else None, seconds=t.seconds,
                 tokens_out=t.tokens_out, end=t.end_reason() if t.error else "finished", error=t.error_type) for t in result.trials]
    (work / "scores.json").write_text(json.dumps(rows, indent=2))
    print(rows)
    if len(rows) != len(folders) or any(r["passed"] is None for r in rows):
        raise SystemExit("incomplete scores")


if __name__ == "__main__":
    score(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else None)
