"""RunPod: train on a RunPod GPU pod, and serve base models and trained versions from one.

Like Modal, RunPod is compute: OpenTrain runs its own trainer (``gpu_train``: SFT, rejection
sampling, on-policy distillation, RL) on a pod, from the public image ``vllm/vllm-openai`` (torch,
vLLM, transformers), on your RunPod account (key: ``/connect runpod`` or ``RUNPOD_API_KEY``).

Training. A detached worker creates a pod (the first of the GPUs that has capacity; community cloud
first, then secure), whose start command runs ``runpod_agent`` (shipped in the pod's environment).
The worker posts the trainer, the graders and the rows to the agent, follows its events, downloads
the adapter (kept under the project's state, so a later pod can serve it), then tells the same pod to
serve it. The checkpoint is ``runpod://<job_id>``. Cancelling or failing deletes the pod.

Serving. ``endpoint(base, adapter)`` reuses the live pod serving ``base`` (uploading the adapter and
restarting vLLM when it is missing) or creates one. Pods do not scale to zero: the agent deletes its
own pod after 15 idle minutes (``OPENTRAIN_RUNPOD_IDLE``) and after 12 hours in any case, so nothing
bills on after OpenTrain is gone. For that it is given your key in the pod's environment (visible
only to your account). Requests carry a key OpenTrain generated (``OPENTRAIN_RUNPOD_KEY``).

Cost. Billed per second at the pod's own hourly price (the ``cost`` RunPod reports for it), from
creation to deletion; serving is attributed per answer like Modal's (latency x price / answers in
flight). RunPod's bill is the truth.

API: https://docs.runpod.io/api-reference-v2 (read 2026-11-26): ``POST /v2/pods`` with ``name``,
``image``, ``gpu {id, count}``, ``cloud``, ``disk``, ``ports ["8000/http"]``, ``env``,
``entrypoint``/``cmd``; ``GET /v2/pods/{id}`` (``status``, ``cost``); ``DELETE /v2/pods/{id}``.
HTTP ports are reached at ``https://<id>-<port>.proxy.runpod.net`` (100 s per request).
"""

from __future__ import annotations

import base64
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from opentrain.kernel.plugs import Endpoint, JobStatus, TrainSpec
from opentrain.recipes.backends import (
    JobStore,
    answering_on,
    check,
    serving_key_for,
    spec_from_dict,
    spec_to_dict,
    worker_main,
)
from opentrain.recipes.backends.checkpoints import cap_note, saved_note
from opentrain.recipes.models import SERVE_VLLM

API = "https://api.runpod.io/v2"
IMAGE = f"vllm/vllm-openai:v{SERVE_VLLM}"
KEY_ENV = "RUNPOD_API_KEY"
SERVE_KEY_ENV = "OPENTRAIN_RUNPOD_KEY"
SERVE_KEY_ID = "runpod-serve"
HERE = Path(__file__).resolve().parent

# OpenTrain GPU name -> RunPod GPU type ids (https://docs.runpod.io/references/gpu-types.md)
GPU_IDS = {
    "L4": ["NVIDIA L4"],
    "RTX4090": ["NVIDIA GeForce RTX 4090"],
    "L40S": ["NVIDIA L40S"],
    "A100-80GB": ["NVIDIA A100 80GB PCIe", "NVIDIA A100-SXM4-80GB"],
    "H100": ["NVIDIA H100 80GB HBM3", "NVIDIA H100 PCIe"],
    "H200": ["NVIDIA H200"],
    "B200": ["NVIDIA B200"],
}
# $/hour, community cloud, https://www.runpod.io/pricing (updated 2026-11-12, read 2026-11-26).
# Estimates only: a pod's real price is what RunPod reports for it.
HOURLY = {"L4": 0.44, "RTX4090": 0.34, "L40S": 0.79, "A100-80GB": 1.19, "H100": 1.99, "H200": 3.59, "B200": 5.98}


class RunPodError(RuntimeError):
    pass


def api_key() -> str | None:
    """``/connect runpod``, ``RUNPOD_API_KEY``, or the key ``runpodctl`` keeps in ``~/.runpod/config.toml``
    (``runpodctl doctor`` writes it), so a machine already signed in to RunPod's CLI needs nothing more."""
    from opentrain.kernel import credentials

    return credentials.env_for("runpod", KEY_ENV) or runpodctl_key()


def runpodctl_key() -> str | None:
    """The key RunPod's own tools keep in ``~/.runpod/config.toml``: ``[default] api_key`` (``flash
    login``, runpod-python) or the top-level ``apikey`` (``runpodctl``)."""
    import tomllib

    path = Path(os.environ.get("RUNPOD_CONFIG") or Path.home() / ".runpod" / "config.toml")
    try:
        doc = tomllib.loads(path.read_text())
    except (OSError, ValueError):
        return None
    key = (doc.get("default") or {}).get("api_key") or doc.get("apikey") or doc.get("apiKey")
    return str(key).strip() if key and str(key).strip() else None


GRAPHQL = "https://api.runpod.io/graphql"
CONSOLE = "https://console.runpod.io"


def _graphql(query: str, variables: dict | None = None) -> dict[str, Any]:
    req = urllib.request.Request(GRAPHQL, data=json.dumps({"query": query, "variables": variables or {}}).encode(),
                                 headers={"Content-Type": "application/json", "User-Agent": "opentrain"})
    with urllib.request.urlopen(req, timeout=30) as r:  # noqa: S310 - fixed https host
        out = json.loads(r.read())
    if out.get("errors"):
        raise RunPodError("RunPod: " + "; ".join(e.get("message", "?") for e in out["errors"]))
    return out.get("data") or {}


def login_start() -> dict[str, str]:
    """Start a browser sign-in (the approval flow RunPod's own ``flash login`` uses): returns the
    request id and the console URL where the user approves it."""
    req = _graphql("mutation { createFlashAuthRequest { id status expiresAt } }").get("createFlashAuthRequest") or {}
    if not req.get("id"):
        raise RunPodError("RunPod did not start a sign-in request")
    return {"request": req["id"], "url": f"{CONSOLE}/flash/login?request={req['id']}"}


def login_check(request: str) -> str | None:
    """``None`` while waiting; once approved, keeps the key in OpenTrain's auth store and returns a
    hint of it. Raises when the request was denied or expired."""
    from opentrain.kernel import integrations

    q = "query($id: String!) { flashAuthRequestStatus(flashAuthRequestId: $id) { status apiKey } }"
    st = _graphql(q, {"id": request}).get("flashAuthRequestStatus") or {}
    if st.get("apiKey") and st.get("status") in ("APPROVED", "CONSUMED"):
        integrations.connect("runpod", st["apiKey"])
        return st["apiKey"][:6] + "…"
    if st.get("status") in ("DENIED", "EXPIRED", "CONSUMED"):
        raise RunPodError(f"RunPod sign-in {str(st['status']).lower()}")
    return None


def browser_login(*, open_browser: bool = True, timeout: float = 600, say=print) -> str:
    """Sign in to RunPod in the browser, no key pasted. Returns a hint of the key."""
    import webbrowser

    start = login_start()
    say(f"Approve OpenTrain's access in your browser:\n  {start['url']}")
    if open_browser:
        webbrowser.open(start["url"])
    end = time.time() + timeout
    while time.time() < end:
        hint = login_check(start["request"])
        if hint:
            return hint
        time.sleep(2)
    raise RunPodError("RunPod sign-in timed out")


def _api(method: str, path: str, body: dict | None = None, *, timeout: float = 60) -> tuple[int, Any]:
    key = api_key()
    if not key:
        raise RunPodError(f"no RunPod key: connect RunPod in Settings, or set {KEY_ENV}")
    req = urllib.request.Request(API + path, method=method, data=json.dumps(body).encode() if body else None,
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - fixed https host
            raw = r.read()
            return r.status, json.loads(raw) if raw else None
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw)
        except ValueError:
            return e.code, {"error": raw.decode(errors="replace")[:500]}


def serving_key() -> str:
    return serving_key_for(SERVE_KEY_ENV, SERVE_KEY_ID)


TRAIN_GPUS = ("RTX4090", "L4", "L40S", "A100-80GB", "H100", "H200", "B200")
"""Every GPU type here (``GPU_IDS``) OpenTrain's loop can train on."""


def _job_gpus(spec: TrainSpec) -> list[str]:
    """The GPUs a training pod may land on: the person's or agent's choice (``train gpu`` or job_start's gpu, one
    name or a list), else every RunPod GPU that holds the run (``hardware.train_memory``); ``quote`` lists those
    in ``hardware.options``' order. Launch and estimate use the same list."""
    from opentrain.recipes import hardware
    from opentrain.recipes.backends.modal_backend import ModalError, _seq_tokens, loop_gpu

    g = spec.extra.get("gpu")
    if g:
        chosen = list(g) if isinstance(g, (list, tuple)) else [g]
        if unknown := [x for x in chosen if x.partition(":")[0] not in HOURLY]:
            raise ValueError(f"RunPod has no {', '.join(unknown)} here (it trains on {', '.join(HOURLY)})")
        return chosen
    teacher = spec.extra.get("teacher") if spec.method == "opd" else None
    need = hardware.train_memory(spec.base_model, spec.method, teacher, spec.max_tokens, _seq_tokens(spec),
                                 rollouts=spec.extra.get("rollouts"))
    fits = [x for x in TRAIN_GPUS if hardware.train_fits(x, need)]
    if not fits:
        try:
            loop_gpu(spec.base_model, spec.method, teacher, spec.max_tokens, rollouts=spec.extra.get("rollouts"))  # raises with what it needs
        except ModalError as exc:
            raise RunPodError(str(exc)) from None
        raise RunPodError(f"{spec.base_model}: no RunPod GPU here holds this run")
    return fits


def quote(spec: TrainSpec, smoke: dict[str, Any] | None = None) -> dict[str, Any]:
    """Minutes and dollars on each RunPod GPU that holds the run, at RunPod's prices, in
    ``hardware.options``' order (``modal_backend.quote``, with the pod's 10 GB image pull added to the start-up)."""
    from opentrain.recipes.backends import modal_backend

    return modal_backend.quote(spec, smoke, gpus=_job_gpus(spec), price=_rate, extra_setup_s=300, trainer="runpod")


def _rate(gpu: str) -> float:
    """$/s of a pod with ``gpu`` (``H200:2``: two), from ``HOURLY``."""
    kind, _, n = gpu.partition(":")
    return HOURLY[kind] * int(n or 1) / 3600  # only GPUs RunPod prices here reach it (_job_gpus)


IDLE_DEFAULT = 900


def idle_seconds() -> int:
    """How long a RunPod serving pod waits without a request before it deletes itself: ``OPENTRAIN_RUNPOD_IDLE``
    seconds, or 900 when it is unset or not a positive number (a bad value never breaks a job or the pod)."""
    try:
        value = int(float(os.environ.get("OPENTRAIN_RUNPOD_IDLE", IDLE_DEFAULT)))
    except (TypeError, ValueError, OverflowError):
        return IDLE_DEFAULT
    return value if value > 0 else IDLE_DEFAULT


def create_pod(name: str, gpus: list[str], *, log=print, clouds=("COMMUNITY", "SECURE")) -> dict[str, Any]:
    """A pod running the agent on the first GPU with capacity. Raises with every refusal if none."""
    agent = base64.b64encode((HERE / "runpod_agent.py").read_bytes()).decode()
    env = {"OT_BOOT": agent, "OT_TOKEN": serving_key(), "OT_RUNPOD_KEY": api_key() or "",
           "OT_IDLE": str(idle_seconds()),
           "OT_MAX_HOURS": os.environ.get("OPENTRAIN_RUNPOD_MAX_HOURS", "12"), "HF_HUB_ENABLE_HF_TRANSFER": "0",
           # known crashes, off on every GPU (the same as SAFE_ENV in opentrain_modal.py)
           "VLLM_USE_FLASHINFER_SAMPLER": "0", "VLLM_USE_DEEP_GEMM": "0", "USE_HUB_KERNELS": "0",
           "HF_HUB_DISABLE_KERNELS": "1"}
    if os.environ.get("HF_TOKEN"):
        env["HF_TOKEN"] = os.environ["HF_TOKEN"]
    refusals = []
    for gpu in gpus:
        kind, count = gpu.split(":")[0], int(gpu.split(":")[1]) if ":" in gpu else 1  # H200:2: two on one pod
        for gid in GPU_IDS.get(kind, [kind]):
            for cloud in clouds:
                body = {"name": name[:60], "image": IMAGE, "gpu": {"id": gid, "count": count}, "cloud": cloud,
                        "disk": 80, "ports": ["8000/http"], "env": env, "entrypoint": ["/bin/bash", "-c"],
                        "cmd": ["echo \"$OT_BOOT\" | base64 -d > /opt/ot_agent.py && exec python3 /opt/ot_agent.py"]}
                for attempt in range(3):
                    code, out = _api("POST", "/pods", body)
                    if code != 429:
                        break
                    time.sleep(10 * (attempt + 1))
                if code in (200, 201) and out and out.get("id"):
                    log(f"pod {out['id']} created: {gid} ({cloud.lower()} cloud), ${out.get('cost', '?')}/h")
                    return {"id": out["id"], "gpu": gpu, "gpu_id": gid, "cloud": cloud,
                            "hourly": float(out.get("cost") or HOURLY[kind] * count),
                            "url": f"https://{out['id']}-8000.proxy.runpod.net"}
                if code == 402:
                    raise RunPodError("RunPod says the account balance is too low to start a pod")
                if code == 401:
                    raise RunPodError("RunPod refused the key (401): check the RunPod key in Settings")
                refusals.append(f"{gid}/{cloud.lower()}: {code} {str((out or {}).get('error') or out)[:120]}")
    raise RunPodError("no RunPod GPU available: " + "; ".join(refusals))


def delete_pod(pod_id: str, log=None, record=None) -> bool:
    """Terminate the pod (``DELETE``: stopping would keep billing its disk), retried, and checked: 204 or
    404 means it is gone. Says so in ``log`` either way, and hands ``record`` the job's ``release`` record. A
    failed delete keeps the registry entry, so ``reconcile`` tries again."""
    from opentrain.serve.gpus import forget, release_record, runpod_terminate

    ok, msg = runpod_terminate(pod_id)
    if ok:
        forget(pod_id)
    if record:
        record(release_record("released" if ok else "failed", msg))
    if log:
        log(("GPU released: " + msg) if ok else f"{msg}. It may still be billing: run `opentrain gpus --stop`")
    return ok


POD_WORK = "/work"
"""The agent's work folder on the pod (``runpod_agent.WORK``): adapters are under ``adapters/<name>``."""


def _serve_body(base: str, adapters: dict[str, int], gpu: str | None = None) -> dict[str, Any]:
    """What ``/serve`` takes: the ``vllm serve`` command (``models.serve_command``, the one Modal and a local
    server run) behind the agent's proxy, eager (a pod restarts vLLM for each new adapter); split over the pod's
    GPUs when it has several (``gpu``: ``H200:2``)."""
    from opentrain.recipes.backends.modal_backend import gpu_count
    from opentrain.recipes.models import serve_command

    cmd = serve_command(base, adapters={n: (f"{POD_WORK}/adapters/{n}", r) for n, r in adapters.items()},
                        host="127.0.0.1", port=8001, eager=True, tensor_parallel=gpu_count(gpu))
    return {"base": base, "adapters": adapters, "cmd": cmd}


def _agent(url: str, method: str, path: str, body: bytes | dict | None = None, *, timeout: float = 90,
           raw: bool = False) -> Any:
    data = json.dumps(body).encode() if isinstance(body, dict) else body
    req = urllib.request.Request(url + path, data=data, method=method,
                                 headers={"Authorization": f"Bearer {serving_key()}",
                                          "Content-Type": "application/json" if isinstance(body, dict)
                                          else "application/octet-stream"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - the pod's proxy URL
        out = r.read()
    return out if raw else json.loads(out)


def wait_agent(pod: dict[str, Any], *, timeout: float = 1800, log=print, cancelled=lambda: False) -> dict:
    """Until the agent answers and has installed what it needs (image pull + boot: minutes)."""
    end, last, said = time.time() + timeout, "", 0.0
    while time.time() < end:
        if cancelled():
            raise RunPodError("cancelled")
        try:
            h = _agent(pod["url"], "GET", "/health", timeout=20)
            if h.get("ready"):
                if h.get("boot_error"):
                    raise RunPodError(f"the pod could not install its packages: {h['boot_error']}")
                return h
            last = "installing packages"
        except RunPodError:
            raise
        except Exception as e:  # noqa: BLE001 - proxy 404/502 until the container listens
            last = str(e)[:120]
            code, info = _api("GET", f"/pods/{pod['id']}")
            if code == 404 or (info or {}).get("status") in ("TERMINATED", "ERROR", "EXITED"):
                raise RunPodError(f"pod {pod['id']} stopped while starting: {(info or {}).get('status', code)}") from e
        if time.time() - said > 60:
            log(f"waiting for the pod: {last}")
            said = time.time()
        time.sleep(10)
    raise RunPodError(f"pod {pod['id']} did not come up in {int(timeout / 60)} minutes: {last}")


class RunPodBackend:
    name = "runpod"

    def __init__(self, state: Path):
        self.store = JobStore(state)
        self.state = Path(state)

    def available(self) -> tuple[bool, str]:
        if not api_key():
            return False, f"connect RunPod in Settings (or set {KEY_ENV})"
        return True, "ready: GPU pods on your RunPod account (sft, rejection, opd, rl)"

    def estimate(self, spec: TrainSpec) -> float:
        return self.quote(spec)["usd"]

    def quote(self, spec: TrainSpec, smoke: dict[str, Any] | None = None) -> dict[str, Any]:
        check("runpod", spec)
        return quote(spec, smoke)

    def launch(self, spec: TrainSpec) -> str:
        check("runpod", spec)
        ok, why = self.available()
        if not ok:
            raise RuntimeError(f"runpod backend unavailable: {why}")
        if not Path(spec.data).is_file():
            raise FileNotFoundError(f"training data {spec.data} does not exist")
        gpus = _job_gpus(spec)
        if not spec.extra.get("gpu"):
            try:  # nobody chose: in the quote's order
                gpus = list(spec.extra.get("gpu_order") or self.quote(spec)["gpus"])
            except ValueError:
                pass
        job = self.store.new(self.name, spec, detail=f"creating a RunPod pod ({gpus[0]})", gpu=gpus)
        self.store.spawn("opentrain.recipes.backends.runpod_backend", job["job_id"],
                         env={KEY_ENV: api_key() or "", SERVE_KEY_ENV: serving_key()})
        return job["job_id"]

    def status(self, job_id: str) -> JobStatus:
        return self.store.status(job_id)

    def cancel(self, job_id: str) -> None:
        """Ask the worker to delete the pod. A worker that is gone cannot: delete it from here."""
        from opentrain.recipes.backends import pid_alive

        self.store.request_cancel(job_id)
        job = self.store.load(job_id)
        if job["state"] not in ("succeeded", "failed", "cancelled") and job.get("pod") and not pid_alive(job.get("pid")):
            from opentrain.serve.gpus import write_release

            got: dict[str, Any] = {}
            ok = delete_pod(job["pod"], log=lambda line: self.store.log(job["job_id"], line), record=got.update)
            # cancelled either way (nothing follows the job any more); the release says whether the pod is gone
            write_release(self.store, job["job_id"], got, state="cancelled",
                              detail="cancelled; the pod was terminated from here" if ok else
                              f"cancelled, but {got['evidence']}: it may still be billing (opentrain gpus --stop)")


def adapter_path(job_id: str) -> Path:
    """Where OpenTrain keeps a RunPod-trained adapter, so a later pod can serve it (job ids are unique)."""
    from opentrain.server.service import data_home

    d = Path(os.environ.get("OPENTRAIN_RUNPOD_ADAPTERS") or data_home() / "runpod-adapters")
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{job_id}.tar.gz"


def run(store: JobStore, job: dict[str, Any]) -> None:
    from opentrain.recipes.backends.modal_backend import _rows, loop_row, sft_row, template_rows

    jid = job["job_id"]
    spec = spec_from_dict(job["spec"])
    # sft keeps an agent trace whole (loss on every assistant turn); the sampling methods take prompts
    rows = [sft_row(r) if spec.method == "sft" else loop_row(r, spec.method) for r in template_rows(spec, _rows(spec.data))]
    gpus = job.get("gpu") or ["L40S"]

    def log(line: str) -> None:
        store.log(jid, line)

    log(f"{len(rows)} examples; {spec.method} on {spec.base_model}; LoRA rank {spec.lora_rank}; GPU {' or '.join(gpus)}")
    pod = create_pod(f"opentrain-{jid}", gpus, log=log)
    from opentrain.serve.gpus import remember

    remember("runpod", "training", pod["id"], name=f"opentrain-{jid}", job_id=jid, state_dir=str(store.root.parent),
             usd_per_hour=pod["hourly"])
    from opentrain.serve.gpus import release_record

    store.update(jid, pod=pod["id"], detail=f"pod {pod['id']} starting on {pod['gpu_id']}",
                 release=release_record("pending", f"pod {pod['id']} is held by this job until it ends"))
    t0, per_s = time.time(), pod["hourly"] / 3600
    keep = False
    try:
        wait_agent(pod, log=log, cancelled=lambda: store.cancel_requested(jid))
        files = {"gpu_train.py": (HERE / "gpu_train.py").read_text(),
                 "algorithm.py": (HERE / "algorithm.py").read_text(),
                 "defaults.py": (HERE.parent / "defaults.py").read_text(),
                 "checkpoints.py": (HERE / "checkpoints.py").read_text(),
                 "windows.py": (HERE.parent / "data" / "windows.py").read_text(),
                 "graders.py": (HERE.parents[1] / "evals" / "graders.py").read_text()}
        _agent(pod["url"], "POST", "/train", {"spec": spec_to_dict(spec), "rows": rows, "files": files,
                                              "job_id": jid}, timeout=95)
        store.update(jid, detail=f"training on {pod['gpu_id']}")
        n = 0
        while True:
            cost = round((time.time() - t0) * per_s, 4)
            if store.cancel_requested(jid):
                log("cancelled; deleting the pod")
                store.update(jid, state="cancelled", cost_usd=cost, detail="cancelled; no adapter saved")
                return
            try:
                got = _agent(pod["url"], "GET", f"/events?after={n}", timeout=30)
            except Exception as e:  # noqa: BLE001 - a proxy hiccup; the pod's status decides
                try:
                    code, info = _api("GET", f"/pods/{pod['id']}")
                except Exception:  # noqa: BLE001 - this machine is offline too: the pod trains on; wait
                    code, info = 0, {}
                if code == 404 or (info or {}).get("status") in ("TERMINATED", "ERROR", "EXITED"):
                    raise RunPodError(f"pod {pod['id']} stopped during training") from None
                log(f"no events ({str(e)[:80]}); retrying")
                time.sleep(10)
                continue
            n = got["next"]
            from opentrain.recipes.backends.algorithm import facts_of, metrics_of

            for ev in got["events"]:
                if ev["event"] in ("started", "step", "settings", "notice") or ev.get("match"):  # what the run measured about itself
                    from opentrain.recipes.backends.runtime import fold

                    store.update_with(jid, lambda j, ev=ev: {"runtime": fold(j.get("runtime") or {}, ev,
                                                                             gpu=pod.get("gpu"), usd_per_hour=pod.get("hourly"))})
                if ev["event"] == "notice":
                    log(f"notice: {ev.get('text')}")
                elif ev["event"] == "step":
                    total = ev["total"] or 1
                    extra = {k: ev[k] for k in ("reward", "kl") if k in ev}
                    shown = (f" · reward {ev['reward']:.0%}" if "reward" in ev else "") + (
                        f" · kl {ev['kl']:.3f}" if "kl" in ev else "")
                    store.update(jid, progress=round(ev["step"] / total, 4), loss=ev["loss"], cost_usd=cost,
                                 detail=f"step {ev['step']}/{total} · loss {ev['loss']:.3f}{shown} · {pod['gpu']}",
                                 **extra, metrics=metrics_of(ev))
                    log(f"step {ev['step']}/{total} loss {ev['loss']:.4f}"
                        + "".join(f" {k}={v}" for k, v in extra.items()))
                elif ev["event"] == "log":
                    log(ev["note"])
                    store.update(jid, detail=f"{ev['note']} · {pod['gpu']}", cost_usd=cost, **facts_of(ev))
                elif ev["event"] == "checkpoint":
                    # a save on the pod's disk: it survives a crash of the trainer, not the pod, which is deleted
                    # when the job fails or is cancelled. So it is not recorded as something to resume from.
                    log(f"{saved_note(ev['step'])} on the pod ({ev['path']}); RunPod jobs cannot resume from it")
                    store.update(jid, cost_usd=cost)
                elif ev["event"] == "error":
                    if ev.get("trace"):
                        log(ev["trace"])
                    raise RunPodError(ev["error"])
                elif ev["event"] == "done":
                    tar = _agent(pod["url"], "GET", f"/adapter?name={jid}", timeout=95, raw=True)
                    path = adapter_path(jid)
                    path.write_bytes(tar)
                    log(f"adapter downloaded: {path} ({len(tar) // 1024} KB)")
                    cost = round((time.time() - t0) * per_s, 4)
                    _remember(spec.base_model, pod, {jid: spec.lora_rank})
                    _agent(pod["url"], "POST", "/serve", _serve_body(spec.base_model, {jid: spec.lora_rank}))
                    keep = True
                    patch = {"rounds": ev["rounds"]} if ev.get("rounds") else {}
                    capped = f"{cap_note(ev.get('step') or 0)} · " if ev.get("stopped_at_cap") else ""
                    if ev.get("stopped_on_collapse"):  # the adapter is the last healthy step's
                        from opentrain.recipes.backends.gpu_train import settings

                        of = int(settings({"method": spec.method, "extra": spec.extra})["steps"])
                        patch["partial"] = {"step": ev["step"], "of": of, "why": "the student's answers collapsed"}
                        capped = f"stopped at step {ev['step']}/{of}, the last before the answers collapsed · "
                    idle_min = round(idle_seconds() / 60, 1)
                    store.update(jid, state="succeeded", progress=1.0, checkpoint=f"runpod://{jid}", cost_usd=cost,
                                 adapter_rank=spec.lora_rank, **patch,
                                 release=release_record("not_needed", f"pod {pod['id']} was handed to serving the "
                                                        f"adapter; it deletes itself after {idle_min:g} idle minutes"),
                                 detail=f"{capped}done in {round((time.time() - t0) / 60, 1)} min on {pod['gpu']} · "
                                        f"${cost:.2f}; the pod now serves it and stops itself after {idle_min:g} idle minutes")
                    return
            time.sleep(5)
    finally:
        if keep:  # the pod now serves the adapter: tracked as serving, it deletes itself when idle
            from opentrain.serve.gpus import remember

            remember("runpod", "serving", pod["id"], name=f"opentrain-{jid}", base=spec.base_model,
                     usd_per_hour=pod["hourly"])
        else:
            from opentrain.serve.gpus import record_release

            delete_pod(pod["id"], log=log, record=lambda rec: record_release(store, jid, pod["id"], rec))


# ------------------------------------------------------------------ serving

_lock = threading.Lock()
_inflight = {"n": 0}


def _pods_path() -> Path:
    from opentrain.server.service import data_home

    return Path(os.environ.get("OPENTRAIN_RUNPOD_STATE") or data_home() / "runpod.json")


def _pods() -> dict[str, Any]:
    try:
        return json.loads(_pods_path().read_text())
    except (OSError, ValueError):
        return {}


def _remember(base: str, pod: dict[str, Any], adapters: dict[str, int]) -> None:
    d = _pods()
    d[base] = {**pod, "adapters": adapters, "since": time.time()}
    p = _pods_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, indent=1))


def _alive(pod: dict[str, Any]) -> dict | None:
    try:
        return _agent(pod["url"], "GET", "/health", timeout=20)
    except Exception:  # noqa: BLE001
        return None


def _extra(base: str) -> dict | None:
    from opentrain.recipes.models import request_extra

    return request_extra(base) or None


def endpoint(base: str, adapter: str | None = None, rank: int = 32, gpu: str | list[str] | None = None) -> Endpoint:
    """The pod serving ``base`` (and ``adapter``), creating it or adding the adapter when needed. ``gpu``: the
    GPU(s) the project wants it served on (Modal's names, ``modal_backend.serve_gpu``); a pod on another GPU
    is replaced. None: no preference (a running pod stays; a new one goes on the GPUs that hold it, highest published peak first)."""
    from opentrain.kernel.progress import note_server

    ep = _endpoint(base, adapter, rank, gpu)
    idle = idle_seconds()
    note_server(f"the RunPod pod serving {base} stays up until {round(idle / 60, 1):g} idle minutes pass, then deletes itself "
                f"(${hourly(base):.2f}/h while up; OPENTRAIN_RUNPOD_IDLE sets the wait). `opentrain gpus --stop` "
                "deletes it now")
    return ep


def _endpoint(base: str, adapter: str | None, rank: int, gpu: str | list[str] | None = None) -> Endpoint:
    from opentrain.recipes.backends.modal_backend import serve_gpu
    from opentrain.recipes.models import look_up

    look_up(base)  # its context and size, read once from the Hub: the command and the GPUs follow them
    gpus = serve_gpu(base, gpu)
    if unknown := [g for g in gpus if g.partition(":")[0] not in GPU_IDS]:
        if gpu:  # the person's or agent's own choice: refused, never swapped for another
            raise ValueError(f"RunPod has no {', '.join(unknown)} here (it serves on {', '.join(GPU_IDS)})")
        gpus = [g for g in gpus if g not in unknown]  # the ones that hold it and RunPod has
        if not gpus:
            raise ValueError(f"no GPU RunPod has here holds {base} (it serves on {', '.join(GPU_IDS)})")
    serving_key()
    with _lock:
        cur = _pods().get(base)
        health = _alive(cur) if cur else None
        if health and gpu and cur.get("gpu") and cur["gpu"] not in gpus:
            from opentrain.kernel.progress import say

            say(f"moving the {base} server from {cur['gpu']} to {' or '.join(gpus)}: it restarts on a new pod")
            delete_pod(cur["id"], log=say)
            health = None
        want = dict((cur or {}).get("adapters") or {}) if health else {}
        if adapter:
            want[adapter] = rank
        if health and set(want) <= set(health.get("serving") or []) and health.get("base") == base:
            return Endpoint(base_url=cur["url"] + "/v1", model=adapter or "base", api_key_env=SERVE_KEY_ENV,
                            extra=_extra(base))
        if not health:
            from opentrain.kernel.progress import cancelled, say
            from opentrain.serve.gpus import remember

            cur = create_pod(f"opentrain-serve-{base.split('/')[-1]}", gpus, log=say)
            remember("runpod", "serving", cur["id"], name=f"opentrain-serve-{base.split('/')[-1]}", base=base,
                     usd_per_hour=cur["hourly"])
            try:
                wait_agent(cur, log=say, cancelled=cancelled)
            except BaseException:  # a failed start, a cancel, a stop: never leave a pod booting with no one to use it
                delete_pod(cur["id"], log=say)
                raise
        for name in want:
            if name not in ((health or {}).get("serving") or []):
                src = adapter_path(name)
                if not src.is_file():
                    raise RunPodError(f"the adapter for {name} is not on this machine ({src})")
                _agent(cur["url"], "POST", f"/adapter?name={name}", src.read_bytes(), timeout=95)
        _agent(cur["url"], "POST", "/serve", _serve_body(base, want, cur.get("gpu")))
        _remember(base, cur, want)
        return Endpoint(base_url=cur["url"] + "/v1", model=adapter or "base", api_key_env=SERVE_KEY_ENV,
                            extra=_extra(base))


def hourly(base: str) -> float:
    return float((_pods().get(base) or {}).get("hourly") or 1.0)


def answering(base: str):
    """Count answers in flight on a pod; yields a function giving this answer's share of its price."""
    return answering_on(_lock, _inflight, lambda s: s * hourly(base) / 3600)


_ready: dict[tuple[str, str], float] = {}


def wait_ready(ep: Endpoint, timeout: float = 1500) -> None:
    """Until vLLM on the pod lists the model (it restarts when adapters are added)."""
    from opentrain.kernel.progress import check

    if time.time() - _ready.get((ep.base_url, ep.model), 0) < 60:
        return
    t_end, last = time.time() + timeout, ""
    while time.time() < t_end:
        from opentrain import USER_AGENT

        check()  # a cancelled job stops waiting (the pod deletes itself when idle)
        req = urllib.request.Request(f"{ep.base_url}/models", headers={"Authorization": f"Bearer {serving_key()}",
                                                                       "User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310
                names = [m["id"] for m in json.loads(r.read().decode()).get("data", [])]
                if ep.model in names:
                    _ready[(ep.base_url, ep.model)] = time.time()
                    return
                last = f"{ep.model} not among {names}"
        except Exception as exc:  # noqa: BLE001
            last = str(exc)[:160]
        time.sleep(5)
    raise RunPodError(f"{ep.base_url} did not come up: {last}")


if __name__ == "__main__":
    raise SystemExit(worker_main(sys.argv[1:], run))
