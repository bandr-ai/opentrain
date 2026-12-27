"""Who attempts tasks (the base model, a trained version, the person's frontier CLI) and the mining step.

Shared by the chat agent's tools (``service.py``) and the evaluator.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import UTC
from pathlib import Path
from typing import Any

from opentrain.evals.registry import Registry, Version
from opentrain.kernel.plugs import AgentRunner, Endpoint
from opentrain.kernel.record import Run
from opentrain.kernel.trainfile import Trainfile

Say = Callable[[str], None]


def parse_provider(text: str | None) -> tuple[str, str | None] | None:
    """``provider  https://host/v1 key ENV_NAME price 0.2 0.6`` -> (base_url, key env).

    The key itself is never stored, only the variable that holds it. ``price`` (USD per million
    input and output tokens) is read by ``provider_prices``.
    """
    if not text:
        return None
    m = re.match(r"\s*(https?://\S+)(?:\s+key\s+([A-Za-z_][A-Za-z0-9_]*))?(?:\s+price\s+[\d.]+\s+[\d.]+)?\s*$", text)
    if not m:
        raise ValueError("provider must be 'https://host/v1', then optionally 'key ENV_NAME' and "
                         f"'price <in> <out>' (USD per million tokens), not {text!r}")
    return m.group(1).rstrip("/"), m.group(2)


def provider_prices(text: str | None) -> tuple[float, float]:
    m = re.search(r"\bprice\s+([\d.]+)\s+([\d.]+)", text or "")
    return (float(m.group(1)), float(m.group(2))) if m else (0.0, 0.0)


def teacher_runner(tf: Trainfile, *, max_steps: int = 60) -> tuple[AgentRunner, str]:
    """Who attempts the training tasks.

    With a ``provider`` line, the base model itself (the plan's recipe: sample the base model,
    keep its shortest verified pass, so training sharpens what it can already do). Without one,
    the Trainfile's runtime (the user's frontier CLI) is the teacher, and the specialist learns
    from the frontier's shortest verified passes instead.
    """
    from opentrain.evals.runtime import DirectRunner, HeadlessRunner
    from opentrain.evals.runtime.headless import TEACHER_TOOLS

    prov = parse_provider(tf.provider)
    if prov:
        if not tf.base_model:
            from opentrain.kernel.trainfile import NO_BASE_MODEL, TrainfileError

            raise TrainfileError(NO_BASE_MODEL)
        p_in, p_out = provider_prices(tf.provider)
        return DirectRunner(Endpoint(prov[0], tf.base_model, prov[1]), max_steps=max_steps,
                            name=f"base:{tf.base_model}", usd_per_mtok_in=p_in, usd_per_mtok_out=p_out), "base model"
    kind = tf.runtime if tf.runtime in ("claude", "codex") else "claude"
    return (HeadlessRunner(kind, name=f"teacher:{kind}", allowed_tools=TEACHER_TOOLS, tools=TEACHER_TOOLS),
            f"frontier ({kind}, headless)")


def baseline_runner(tf: Trainfile) -> AgentRunner:
    from opentrain.evals.runtime import HeadlessRunner

    prov = parse_provider(tf.provider)
    if prov:
        return teacher_runner(tf)[0]
    kind = tf.runtime if tf.runtime in ("claude", "codex") else "claude"
    return HeadlessRunner(kind, name=f"frontier:{kind}")


def specialist_runner(version: Version, *, max_steps: int = 60, state: Path | None = None,
                      gpus: list[str] | None = None) -> AgentRunner:
    from opentrain.evals.runtime import DirectRunner
    from opentrain.serve.serving import ServingError, endpoint_for, project_gpu

    name = version.model_name
    if state is not None:
        version = Registry(state).served(version)  # a prompt version on a trained one: that one, with the prompt
    if version.checkpoint.startswith("fireworks-sampler://"):  # a snapshot: a sampler on this machine answers for it
        from opentrain.recipes.backends import fireworks

        try:
            ep = fireworks.endpoint(version.base_model, version.checkpoint)
        except fireworks.FireworksError as exc:
            raise ServingError(str(exc)) from None
        return DirectRunner(ep, max_steps=max_steps, name=name, instructions=version.system_prompt)
    ep = endpoint_for(version, gpus or project_gpu(state, version.base_model))  # the scoring chat's GPU when given
    if version.backend == "modal" or (version.is_prompt and version.checkpoint.startswith("modal/")):
        from opentrain.recipes.backends import (
            modal_backend,  # scaled to zero: wait out the cold start once, not in every attempt
        )

        modal_backend.wait_ready(ep)
    return DirectRunner(ep, max_steps=max_steps, name=name, instructions=version.system_prompt)


def baseline_name(tf: Trainfile, registry: Registry) -> str:
    """The scores a new version must beat: the live version's, else the base model's (when it can be
    run through a provider), else the frontier teacher's."""
    cur = registry.current()
    if cur:
        return cur.version
    if parse_provider(tf.provider) and tf.base_model:
        return f"base:{tf.base_model}"
    return f"frontier:{tf.runtime}"


def mine_step(state: Path, tf: Trainfile, run: Run, say: Say, include_repairable: bool = False,
              since: str | None = None, sources: list[str] | None = None,
              progress: Callable[[float | None, str | None], None] | None = None) -> dict[str, Any]:
    """Judge every coding agent's sessions (or only the named trace ``sources``) and build tasks from
    the ones that can be verified. ``say`` gets each line as it happens; ``progress(fraction, detail)``
    follows sessions judged, then tasks certified.

    The counts it reports are this run's (new tasks, rejections, sessions skipped); the stores' totals,
    which include tasks from earlier runs and other miners, are a separate line and a separate field."""
    from collections import Counter
    from datetime import datetime

    from opentrain.data.bench import yield_
    from opentrain.data.mine import mine_all
    from opentrain.data.sessions.from_traces import load_all
    from opentrain.data.tasks import HeldoutStore, Store, split_store, store_mix

    report_progress = progress or (lambda fraction, detail: None)
    cut = None
    if since:
        cut = datetime.fromisoformat(since)
        cut = cut if cut.tzinfo else cut.replace(tzinfo=UTC)
    report_progress(None, "reading sessions")
    sessions, _ = load_all(sources, since=cut)
    from opentrain.data import repo_env
    from opentrain.data.mine import record_rejections

    try:
        repo_env.learn(state, sessions)  # how each repo runs its tests, for sessions that never ran them
    except Exception as exc:  # noqa: BLE001 - inferred commands still work
        say(f"could not read test runners from sessions: {type(exc).__name__}: {exc}")
    repos = {s.cwd for s in sessions if s.cwd}
    agents = ", ".join(f"{n} {a}" for a, n in Counter(s.agent for s in sessions).most_common()) or "none"
    say(f"Found       {len(sessions)} sessions ({agents}) in {len(repos)} folders")
    known = yield_.known_repos(sessions, [])
    verdicts = []
    for k, s in enumerate(sessions, 1):
        verdicts.append(yield_.judge(s, known))
        report_progress(0.2 * k / len(sessions), f"judged {k}/{len(sessions)} sessions")
    eligible = sum(1 for v in verdicts if v.verified or (include_repairable and v.repairable))
    say(f"Judged      {len(sessions)} sessions: {eligible} can be checked by tests; certifying their tasks")
    report = mine_all(verdicts, state, include_repairable=include_repairable, say=say,
                      progress=lambda k, n: report_progress(0.2 + 0.8 * k / n, f"certified {k}/{n} tasks"))
    record_rejections(state, report["rows"], "sessions")
    split = split_store(state, tf.heldout_fraction)
    train_ids, held_ids = Store(state).ids(), HeldoutStore(state).ids()
    rows = report["rows"]
    new = [r["task_id"] for r in rows if r["outcome"] == "accepted"]
    sealed = [t for t in new if t in set(held_ids)]
    rejected = dict(Counter(r["reason"] for r in rows if r["outcome"] == "rejected").most_common())
    skipped = dict(Counter(r["reason"] for r in rows if r["outcome"] == "skipped").most_common())
    top = lambda d: ", ".join(f"{v} {k}" for k, v in list(d.items())[:4])  # noqa: E731
    say(f"This run:   {len(new)} new tasks ({len(sealed)} sealed), {report['kept']} already in the store, "
        f"{report['rejected']} rejected" + (f" ({top(rejected)})" if rejected else ""))
    if new or report["verifiers"]["flaky"]:
        from opentrain.data.mine import verifier_line

        say(f"            {verifier_line(report['verifiers'])}")
    if skipped:
        say(f"            {report['skipped']} of {len(sessions)} sessions skipped ({top(skipped)})")
    mix = store_mix(state)
    say(f"Store:      {mix['training']} training, {mix['sealed']} sealed; training by source: "
        f"{top(mix['by_source']['training']) or 'none'}; sealed by source: {top(mix['by_source']['sealed']) or 'none'}")
    if mix["by_repo"]:
        say("By repo:    " + ", ".join(f"{r} {c['sealed']} sealed / {c['training']} training"
                                       for r, c in list(mix["by_repo"].items())[:8]))
    if (split.get("balance") or {}).get("held_back"):
        held_back = split["balance"]["held_back"]
        say(f"            balance equal: kept {top(held_back)} in training past their repo's share of the sealed set")
    digests = {t.task_id: t.digest() for t in Store(state)}
    run.add("data", sessions=len(sessions), accepted=report["accepted"], rejected=report["rejected"],
            skipped=report["skipped"], reasons=report["reasons"], new=new, train=train_ids,
            heldout_count=len(held_ids), digests=digests, split=split)
    return {"train": train_ids, "heldout": held_ids, "new": new, "new_sealed": sealed, "rejected": rejected,
            "skipped": skipped, "store": mix, "split": split, "report": report}
