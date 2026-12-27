"""Fireworks: LoRA training on Fireworks' serverless Training API, and answers from the trained snapshot.

Fireworks closed managed SFT jobs to new work in Nov 2026; its replacement, the Training API, is a
client-driven loop like Tinker's (``fireworks-ai[training]``, ``FiretitanServiceClient``,
``create_lora_training_client``, ``forward_backward``, ``optim_step``, ``save_weights_for_sampler``).
https://docs.fireworks.ai/fine-tuning/training-api/introduction.md (read 2026-11-26)

Checked against the live API on 2026-11-26 (key from the user's account):

* Serverless training takes only the models Fireworks marks serverless; ``qwen3-4b`` and
  ``qwen3-8b`` are refused ("not available for serverless training"). ``qwen3p6-35b-a3b`` and
  ``muse-glimmer-30b`` are accepted. Small models need dedicated training (GPU hours, from
  $8/h), which this backend does not do.
* The server does not resolve tokenizers: we tokenize here (``fireworks_chat``).
* ``forward_backward(batch, "cross_entropy")`` with ``Datum(ModelInput.from_ints(...),
  {"target_tokens", "weights"})`` trains; ``metrics["loss:sum"]`` is the loss.

The free tier. Fireworks trains some models for free, one run per model at a time, behind paid work
(https://docs.fireworks.ai/fine-tuning/training-api/free-training.md, read 2026-12-26; its blog says through January
7). ``extra.training_tier`` is ``free`` or ``paid``; those models default to ``free``. The tier is always sent, and a
free run Fireworks refuses fails and says so: it is never retried as a paid one, which nobody approved. Only the run
and the sampling inside it are free. Evals come after it, on a session of their own, and bill at the sampler's price.

The SDK needs Python <= 3.14 (its pydantic-core does not build on 3.15), and OpenTrain may run on a
newer one, so the worker and the sampler run under ``uv run --python 3.12 --with fireworks-ai...``,
importing only OpenTrain's standard-library modules through a one-link path shim. Nothing is
installed into OpenTrain's own environment.

Answers. A trained version is the sampler snapshot (``fireworks-sampler://<path>``). Evals ask a
long-lived local process (``fireworks_sampler``) that holds one serverless session per snapshot, takes tools, and
exits when idle. Serving it to other apps needs a dedicated deployment ($8/h
and up, scale to zero after an hour idle), which this backend does not create on its own.

Keeping the weights. The worker promotes its last snapshot to a model in the person's Fireworks account (``promote``):
a snapshot can only be promoted while Fireworks still has the session's records. ``download`` fetches that model's
files with ``firectl``, on the person's browser sign-in: Fireworks refuses an API key there,
and an account it has not opened downloads for.

Prices: https://docs.fireworks.ai/fine-tuning/training-api/serverless.md (read 2026-12-26), USD per million tokens.
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from opentrain import jsonl
from opentrain.kernel.plugs import Endpoint, JobStatus, TrainSpec
from opentrain.recipes.backends import JobStore, check, is_agent_trace

WORKER = "opentrain.recipes.backends.fireworks_worker"
SAMPLER = "opentrain.recipes.backends.fireworks_sampler"
KEY_ENV = "FIREWORKS_API_KEY"
TRAIN_URL = "https://api.fireworks.ai/training/v1/serverless"
TOKEN_ENV = "OPENTRAIN_FIREWORKS_SAMPLER_TOKEN"
SDK = "fireworks-ai[training]==1.2.49"
"""The free tier needs 1.2.43 or newer."""
COOKBOOK = "fireworks-training-cookbook==2026.12.18.1"
"""Fireworks' renderers (``fireworks_chat``). It pins its own transformers and needs fireworks-ai 1.2.46 or newer."""
PYTHON = "3.12"
CHECKPOINT = "fireworks-sampler://"

PRICES_AS_OF = "2026-12-26"
TIERS = ("free", "paid")


@dataclass(frozen=True)
class Model:
    tokenizer: str
    """Its Hugging Face id."""
    size: str
    context: int
    train: float
    """USD per million tokens on the paid tier, as are ``prefill`` and ``sample``."""
    prefill: float
    sample: float
    renderer: str
    """The cookbook renderer it trains and answers with; the one without thinking where the model has that switch."""
    free: bool = False
    traces: bool = True
    """Its renderer keeps an agent trace whole."""


MODELS: dict[str, Model] = {
    "glm-5p3-flash": Model("zai-org/GLM-5.3-Flash", "321B MoE", 200_064, 8.89, 2.96, 7.41, "glm53_flash", free=True),
    "inkling-2-small": Model("thinkingmachines/Inkling-2-Small", "594B MoE", 262_144, 1.50, 0.30, 1.00,
                             "inkling2_disable_thinking", free=True),
    "qwen3p6-35b-a3b": Model("Qwen/Qwen3.6-35B-A3B", "35B MoE (3B active)", 262_144, 2.14, 0.45, 1.335,
                             "qwen3_6_disable_thinking"),
    # its renderer drops the text an answer has beside a tool call (cookbook 2026.12.18.1)
    "muse-glimmer-30b": Model("meta-models/Muse-Glimmer-30B", "30B", 131_072, 5.86, 1.96, 4.88, "muse_glimmer",
                              traces=False),
}
"""Fireworks model id -> what training it takes. Only models whose rendering we checked."""
ALIASES = {m.tokenizer.lower(): fid for fid, m in MODELS.items()}

CHARS_PER_TOKEN = 3.0
"""Pre-launch estimate only; the worker reports cost from real token counts. Low end, so the estimate
is over rather than under."""


def tier_of(spec: TrainSpec, model: Model) -> str:
    """The tier the job trains on: the one it names, else free where Fireworks trains the model for free."""
    tier = (spec.extra or {}).get("training_tier")
    if tier in (None, ""):
        return "free" if model.free else "paid"
    if tier not in TIERS:
        raise ValueError(f"training_tier must be free or paid, not {tier!r}")
    if tier == "free" and not model.free:
        raise ValueError(f"{model.tokenizer} has no free tier on Fireworks; free there: "
                         + ", ".join(m.tokenizer for m in MODELS.values() if m.free))
    return tier


def _rows(spec: TrainSpec) -> list[dict[str, Any]]:
    return [json.loads(line) for line in jsonl.lines(Path(spec.data).read_text()) if line.strip()]


def refuse_traces(spec: TrainSpec, model: Model) -> None:
    if not model.traces and any(is_agent_trace(r) for r in _rows(spec)):
        raise ValueError(f"trainer fireworks cannot train coding agents on {model.tokenizer}: its renderer drops the "
                         "text beside a tool call. On fireworks they train on "
                         + ", ".join(m.tokenizer for m in MODELS.values() if m.traces))


def loop_estimate(spec: TrainSpec, m: Model) -> float:
    """Tokens sampled and trained by rejection sampling or RL, at Fireworks' prices, padded 30%."""
    from opentrain.recipes.backends.gpu_train import settings

    s = settings({"method": spec.method, "extra": spec.extra})
    rows = [ln for ln in Path(spec.data).read_text().splitlines() if ln.strip()]
    prompt = sum(len(ln) for ln in rows) / max(1, len(rows)) / CHARS_PER_TOKEN
    gen = int(s["max_new_tokens"]) * 0.6
    if spec.method == "rejection":
        n = len(rows) * int(s["samples"]) * int(s["rounds"])
        trained = len(rows) * int(s["keep"]) * int(s["rounds"])
    else:
        n = trained = int(s["steps"]) * int(s["prompts_per_step"]) * int(s["samples"])
    usd = (n * (prompt * m.prefill + gen * m.sample) + trained * (prompt + gen) * m.train) / 1e6
    return round(usd * 1.3, 4)


class FireworksError(RuntimeError):
    pass


def model_id(base: str) -> str:
    """``qwen3p6-35b-a3b``, ``fireworks/qwen3p6-35b-a3b``, ``accounts/fireworks/models/...`` or the
    Hugging Face id ``Qwen/Qwen3.6-35B-A3B`` -> the short Fireworks id."""
    b = base.strip()
    for prefix in ("accounts/fireworks/models/", "fireworks/"):
        if b.startswith(prefix):
            b = b[len(prefix):]
    b = ALIASES.get(b.lower(), b)
    if b not in MODELS:
        raise FireworksError(
            f"{base!r} cannot train on Fireworks serverless. Choose one of: "
            + ", ".join(f"{fid} ({m.tokenizer})" for fid, m in MODELS.items())
            + ". Small models (under ~27B) need dedicated Fireworks training, or use trainer modal.")
    return b


def full_name(fid: str) -> str:
    return f"accounts/fireworks/models/{fid}"


def api_key() -> str | None:
    from opentrain.kernel import credentials

    return credentials.env_for("fireworks", KEY_ENV)


def _shim() -> Path:
    """A directory whose only entry links to this ``opentrain`` package, for the 3.12 interpreter's
    path: it must import OpenTrain's pure modules without the newer interpreter's site-packages."""
    from opentrain.server.service import state_home

    pkg = Path(__file__).resolve().parents[2]
    d = state_home() / "pyshim"
    d.mkdir(parents=True, exist_ok=True)
    link = d / "opentrain"
    if not (link.is_symlink() and link.resolve() == pkg):
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(pkg, target_is_directory=True)
    return d


def runner() -> tuple[list[str], dict[str, str]]:
    """The interpreter prefix and environment for the SDK side (worker, sampler)."""
    uv = shutil.which("uv")
    if not uv:
        raise FireworksError("Fireworks needs uv on PATH (https://docs.astral.sh/uv/) to run its SDK on Python 3.12")
    key = api_key()
    if not key:
        raise FireworksError(f"no Fireworks key: connect Fireworks in Settings, or set {KEY_ENV}")
    cmd = [uv, "run", "--quiet", "--no-project", "--python", PYTHON,
           "--with", SDK, "--with", COOKBOOK, "python"]
    return cmd, {KEY_ENV: key, "PYTHONPATH": str(_shim()), "TOKENIZERS_PARALLELISM": "false",
                 "TRANSFORMERS_VERBOSITY": "error"}


class FireworksBackend:
    name = "fireworks"

    def __init__(self, state: Path):
        self.store = JobStore(state)

    def available(self) -> tuple[bool, str]:
        if not shutil.which("uv"):
            return False, "install uv (https://docs.astral.sh/uv/): the Fireworks SDK runs on Python 3.12 through it"
        if not api_key():
            return False, f"connect Fireworks in Settings (or set {KEY_ENV})"
        return True, ("ready: serverless LoRA on "
                      + ", ".join(f"{fid} (free tier)" if m.free else fid for fid, m in MODELS.items())
                      + "; small models need trainer modal")

    @staticmethod
    def _check(spec: TrainSpec) -> None:
        """Methods and recipe settings Fireworks' own loop does not run: refused up front, not dropped."""
        check("fireworks", spec)

    def estimate(self, spec: TrainSpec) -> float:
        FireworksBackend._check(spec)
        m = MODELS[model_id(spec.base_model)]
        tier = tier_of(spec, m)
        if spec.max_tokens > m.context:
            raise ValueError(f"max_tokens={spec.max_tokens} exceeds {m.tokenizer}'s {m.context} on Fireworks")
        refuse_traces(spec, m)
        return 0.0 if tier == "free" else FireworksBackend.paid_estimate(spec, m)

    @staticmethod
    def paid_estimate(spec: TrainSpec, m: Model) -> float:
        if spec.method != "sft":
            return loop_estimate(spec, m)
        # a session longer than max_tokens trains in windows, so nothing past it is saved
        tokens = sum(int(len(line) / CHARS_PER_TOKEN) + 1
                     for line in jsonl.lines(Path(spec.data).read_text()) if line.strip())
        return round(tokens * spec.epochs * m.train / 1e6, 6)

    def launch(self, spec: TrainSpec) -> str:
        FireworksBackend._check(spec)
        ok, why = self.available()
        if not ok:
            raise RuntimeError(f"fireworks backend unavailable: {why}")
        if not Path(spec.data).is_file():
            raise FileNotFoundError(f"training data {spec.data} does not exist")
        fid = model_id(spec.base_model)
        m = MODELS[fid]
        tier = tier_of(spec, m)
        free = tier == "free"
        job = self.store.new(self.name, spec, usd_per_mtok=0.0 if free else m.train,
                             usd_per_mtok_prefill=0.0 if free else m.prefill,
                             usd_per_mtok_sample=0.0 if free else m.sample,
                             fireworks_model=fid, training_tier=tier,
                             **({"paid_estimate_usd": self.paid_estimate(spec, m)} if free else {}),
                             detail="starting on Fireworks' free tier; it can wait behind paid work" if free else
                             f"starting; cost from tokens x ${m.train}/Mtok (Fireworks prices {PRICES_AS_OF})")
        cmd, env = runner()
        self.store.spawn(WORKER, job["job_id"], python=cmd, env=env)
        return job["job_id"]

    def status(self, job_id: str) -> JobStatus:
        return self.store.status(job_id)

    def cancel(self, job_id: str) -> None:
        self.store.request_cancel(job_id)


# ---------------------------------------------------------------- keeping and downloading the weights

API = "https://api.fireworks.ai/v1/"
API_WAITS = (10, 30, 60)
"""Seconds before each new try; Fireworks' 502 page asks for 30."""


def _api(path: str, body: dict[str, Any] | None = None, timeout: float = 300) -> dict[str, Any]:
    """A control-plane call: GET, or POST with a body. Tried again after a 5xx: promoting answered 502 although it had
    worked, and the same call again returned the model (seen 2026-12-26)."""
    req = urllib.request.Request(API + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {api_key()}", "Content-Type": "application/json"})
    for wait in (*API_WAITS, None):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            if e.code < 500 or wait is None:
                raise FireworksError(f"HTTP {e.code}: {e.read().decode(errors='replace')[:500]}") from None
        except OSError as e:
            raise FireworksError(f"Fireworks did not answer: {e}") from None
        time.sleep(wait)
    raise AssertionError("unreachable")


def promote(job_id: str, session: str, snapshot: str, fid: str) -> str:
    """Make the session's ``snapshot`` a model in the person's account and return its full name. Works after the
    session is closed too, while Fireworks keeps its records."""
    rows, token = [], ""
    while True:
        page = _api(f"{session}/checkpoints?" + urllib.parse.urlencode(
            {"pageSize": 200, **({"pageToken": token} if token else {})}))
        rows += page.get("trainingSessionCheckpoints") or page.get("checkpoints") or []
        token = page.get("nextPageToken")
        if not token:
            break
    # Fireworks lists our "name" as run-<hex>-name-<hex>
    ours = [r for r in rows if r.get("promotable") and f"-{snapshot}-" in r["name"].rsplit("/", 1)[-1] + "-"]
    if not ours:
        raise FireworksError(f"no promotable snapshot {snapshot} in {session} ({len(rows)} checkpoints there)")
    name = max(ours, key=lambda r: r.get("createTime") or "")["name"]
    model = f"{session.split('/trainingSessions/')[0]}/models/opentrain-{job_id.removeprefix('fireworks-')}"[:200]
    try:
        _api(f"{name}:promote", {"output_model": model, "base_model": full_name(fid)})
    except FireworksError:
        try:  # an earlier call may have made it and its answer been lost: then it is kept
            _api(model)
        except FireworksError:
            pass
        else:
            return model
        raise
    return model


SIGN_IN = ("Fireworks gives out weights only to a browser sign-in, not to an API key: install firectl "
           "(https://docs.fireworks.ai/tools-sdks/firectl/firectl), run `firectl signin` (it lasts 7 days), and "
           "export again")
ASK = "Fireworks opens weight downloads on request: email support@fireworks.ai with your account ID and this model ID"


def download(store: JobStore, job_id: str, dest: Path) -> list[str]:
    """The trained adapter's files, into ``dest``, fetched by ``firectl``: the download endpoint answers an API key
    with 403 (seen 2026-12-26). A run whose snapshot was not promoted is promoted first."""
    job = store.load(job_id)
    model = job.get("fireworks_output_model")
    if not model:
        if not job.get("fireworks_session"):
            raise ValueError(f"{job_id} has no record of its Fireworks session: promote its snapshot in the "
                             "Fireworks app, then download it with firectl")
        try:
            model = promote(job_id, job["fireworks_session"], job["fireworks_snapshot"], job["fireworks_model"])
        except FireworksError as e:
            raise ValueError(f"Fireworks did not keep {job_id}'s snapshot as a model: {e}") from None
        store.update(job_id, fireworks_output_model=model)
    firectl = shutil.which("firectl")
    if not firectl:
        raise ValueError(f"{model} is kept on Fireworks. {SIGN_IN}")
    _, account, _, name = model.split("/")
    dest.mkdir(parents=True, exist_ok=True)
    p = subprocess.run([firectl, "model", "download", name, str(dest), "--account-id", account, "--quiet"],
                       env={k: v for k, v in os.environ.items() if k != KEY_ENV}, stdin=subprocess.DEVNULL,
                       capture_output=True, text=True)
    if p.returncode:
        said = (p.stderr.strip() or p.stdout.strip())[-500:]
        raise ValueError(f"firectl could not download {model}: {said}"
                         + (f". {ASK}" if "restricted" in said else f". {SIGN_IN}" if "sign" in said else ""))
    config = next(dest.rglob("adapter_config.json"), None)
    if config and config.parent != dest:  # it may use a folder of its own
        for f in list(config.parent.iterdir()):
            f.rename(dest / f.name)
    return sorted(str(f.relative_to(dest)) for f in dest.rglob("*") if f.is_file())


# ---------------------------------------------------------------- answers from a trained snapshot


class _Sampler:
    """One ``fireworks_sampler`` process: a chat-completions server on this machine for one snapshot."""

    def __init__(self, snapshot: str, base: str):
        cmd, env = runner()
        os.environ.setdefault(TOKEN_ENV, secrets.token_urlsafe(24))
        self.proc = subprocess.Popen([*cmd, "-m", SAMPLER, model_id(base), *([snapshot] if snapshot else [])],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     text=True, env={**os.environ, **env}, start_new_session=True)
        ready = self._ready(timeout=600)
        if not ready.get("ready"):
            self.close()
            raise FireworksError(f"the Fireworks sampler did not start: {ready.get('error', 'no reply')}")
        self.url = f"http://127.0.0.1:{ready['port']}/v1"
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0}
        """Everything it was asked so far, by whoever asked: an agent in a container reports no cost of its own."""
        threading.Thread(target=self._follow, daemon=True).start()

    def _follow(self) -> None:
        for line in self.proc.stdout:  # its running totals, printed before each answer is sent
            try:
                self.usage = json.loads(line)["usage"]
            except (ValueError, KeyError, TypeError):
                continue

    def _ready(self, timeout: float) -> dict[str, Any]:
        out: list[str] = []
        t = threading.Thread(target=lambda: out.append(self.proc.stdout.readline()), daemon=True)
        t.start()
        t.join(timeout)
        if not out or not out[0]:
            return {"error": "no answer from the sampler (exited or timed out)"}
        return json.loads(out[0])

    def ask(self, body: dict[str, Any], timeout: float) -> dict[str, Any]:
        req = urllib.request.Request(self.url + "/chat/completions", data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json",
                                              "Authorization": f"Bearer {os.environ[TOKEN_ENV]}"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            raise FireworksError(f"HTTP {e.code}: {e.read().decode(errors='replace')[:500]}") from None
        except OSError as e:
            raise FireworksError(f"the Fireworks sampler did not answer: {e}") from None

    def close(self) -> None:
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=30)
        except Exception:  # noqa: BLE001
            self.proc.kill()


_samplers: dict[tuple[str, str], _Sampler] = {}
_samplers_lock = threading.Lock()


def _sampler(checkpoint: str, base: str) -> _Sampler:
    key = (checkpoint.removeprefix(CHECKPOINT), model_id(base))
    with _samplers_lock:
        s = _samplers.get(key)
        if s is None or s.proc.poll() is not None:
            s = _samplers[key] = _Sampler(*key)
        return s


def endpoint(base: str, checkpoint: str = "") -> Endpoint:
    """A chat endpoint with tools, on this machine, for a trained snapshot, or for the untrained ``base`` without one:
    both rendered as training renders, so before and after differ only in the weights. It lives as long as this
    process. Billed per token at the sampler's price, also for a model trained on the free tier."""
    m = MODELS[model_id(base)]
    return Endpoint(base_url=_sampler(checkpoint, base).url, model=m.tokenizer, api_key_env=TOKEN_ENV,
                    usd_per_mtok_in=m.prefill, usd_per_mtok_out=m.sample)


def billed(ep: Any) -> float | None:
    """Dollars the sampler behind ``ep`` has used since it started, from its own token counts; None for an endpoint
    that is not one of this process's samplers."""
    url = getattr(ep, "base_url", None)
    s = next((s for s in list(_samplers.values()) if s.url == url), None)
    if s is None:
        return None
    return (s.usage["prompt_tokens"] * ep.usd_per_mtok_in + s.usage["completion_tokens"] * ep.usd_per_mtok_out) / 1e6


def sample(checkpoint: str, base: str, messages: list[dict[str, str]], *, max_tokens: int = 512,
           timeout: float = 300.0) -> tuple[str, int, int, float]:
    """(text, prompt tokens, completion tokens, cost) from a trained snapshot."""
    r = _sampler(checkpoint, base).ask({"messages": messages, "max_tokens": max_tokens, "temperature": 0.0}, timeout)
    m = MODELS[model_id(base)]
    p, c = int(r["usage"]["prompt_tokens"]), int(r["usage"]["completion_tokens"])
    return r["choices"][0]["message"]["content"], p, c, round((p * m.prefill + c * m.sample) / 1e6, 6)
