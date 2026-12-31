"""Google Colab: train on a Colab GPU with the compute units of the person's own Google plan.

Colab is compute, like RunPod: OpenTrain's own trainer (``gpu_train``: SFT, rejection sampling, on-policy
distillation, RL) runs in a Colab session. Everything goes through Google's command line for it,
``google-colab-cli`` (the command is ``colab``, Linux and macOS), signed in as the person: OpenTrain never sees the
Google login.

A run. A detached worker asks for a session (``colab new --gpu``: the first of the GPUs that Colab gives), uploads
the trainer and the rows, and starts ``colab_agent`` there. It follows the run's events through one long
``colab exec``, and connects again where it stopped when the connection drops. Then it downloads the adapter and
stops the session, as it does on failure, on cancel and when it is told to stop. A worker that died is cleaned up
from the job's record (``serve.gpus``), and the VM gives itself back an hour after a run nobody collected.

The adapter lands in this project (``.opentrain/models/<job>/adapter``), so the version is one of this machine's:
it is served, exported and scored like a model trained here. Colab serves nothing: its terms do not allow a public
model server.

Cost. Colab bills compute units per hour. Google publishes no table of rates, so an estimate uses the last ones seen
(``UNITS``) and a run uses the rate Colab reports for it (``colab usage``). Dollars are those units at Google's
pay-as-you-go price, so a spend limit holds here too; units that come with a plan are already paid for.

What the CLI prints and how it fails was read from its 0.8.1 source.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from opentrain.kernel.plugs import JobStatus, TrainSpec
from opentrain.recipes.backends import JobStore, check, spec_from_dict, spec_to_dict, worker_main
from opentrain.recipes.backends.colab_agent import MARK, PART

HERE = Path(__file__).resolve().parent
INSTALL = "uv tool install google-colab-cli"
SIGN_IN = "colab sessions"

GPUS = {"T4": ["T4"], "L4": ["L4"], "G4": ["G4"], "A100-40GB": ["A100"], "A100-80GB": ["A100", "--high-mem"],
        "H100": ["H100"]}
"""OpenTrain's GPU name -> what ``colab new --gpu`` takes. An A100 has 80 GB with the high-memory machine."""

UNITS = {"T4": 1.24, "L4": 1.94, "G4": 12.35, "A100-40GB": 7.0, "A100-80GB": 13.1, "H100": 18.05}
"""Compute units per hour, as people reported them between July (H100) and December 2026. Google changes them and
publishes no list: for estimates only."""

USD_PER_UNIT = 0.0999
"""$9.99 for 100 units, Colab's pay-as-you-go price (December 2026)."""

VM = "/content"
"""The session's work folder."""

PINS = ("peft==0.22.0", "transformers==5.22.2")
"""The versions the Modal and RunPod images train with. SFT uses the torch Colab ships."""


class ColabError(RuntimeError):
    pass


# ---------------------------------------------------------------- the CLI


def cli() -> str | None:
    """The ``colab`` command, or None when it is not installed."""
    if path := os.environ.get("OPENTRAIN_COLAB_CLI"):
        return path if Path(path).is_file() else None
    if found := shutil.which("colab"):
        return found
    home = Path.home() / ".local" / "bin" / "colab"  # where `uv tool install` puts it, on PATH or not
    return str(home) if home.is_file() else None


_restored: dict[str, Path] = {}
"""Sessions reached through a record of this run's own (``restore_session``)."""


def _argv(args: tuple[str, ...] | list[str]) -> list[str]:
    path = cli()
    if not path:
        raise ColabError(f"Google's Colab command line is not installed: {INSTALL}")
    auth = os.environ.get("OPENTRAIN_COLAB_AUTH")  # adc: gcloud's login in place of the CLI's own
    own = _restored.get(args[2]) if len(args) > 2 and args[1] == "-s" else None
    return [path, *(["--auth", auth] if auth else []), *(["--config", str(own)] if own else []), *args]


def signed_out(out: str) -> bool:
    """The CLI asked for a Google sign-in, which a call with no terminal cannot answer."""
    return "To authorize colab-cli" in out or "No valid default credentials found" in out


def colab(*args: str, timeout: float = 120) -> tuple[int, str]:
    """``colab <args>``: its exit code and everything it printed. Raises only when it is missing, signed out or
    silent past ``timeout``."""
    try:
        p = subprocess.run(_argv(args), capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        raise ColabError(f"`colab {args[0]}` did not answer in {timeout:.0f} s") from None
    out = (p.stdout + p.stderr).strip()
    if signed_out(out):
        raise ColabError(f"sign in to Google for Colab: run `{SIGN_IN}` in a terminal and follow the link")
    return p.returncode, out


def _last(out: str) -> str:
    """The line of a failure that says why."""
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    return (next((ln for ln in reversed(lines) if ln.startswith("[colab]")), None) or (lines[-1] if lines else "?"))[:400]


_LINE = re.compile(r"^\[(?P<name>[^\]]+)\] (?P<endpoint>\S+) \| Hardware: (?P<gpu>[^|]+?) \| Shape: (?P<shape>[^|]+?) \|")


def sessions(timeout: float = 60) -> list[dict[str, str]]:
    """The account's Colab sessions (a free listing call). ``name`` is ``?`` for one this machine did not start."""
    rc, out = colab("sessions", timeout=timeout)
    if rc:
        raise ColabError(f"could not list Colab sessions: {_last(out)}")
    return [m.groupdict() for line in out.splitlines() if (m := _LINE.match(line))]


def usage() -> dict[str, float] | None:
    """The account's balance and what its open sessions use per hour, in compute units; None when it did not say."""
    try:
        rc, out = colab("usage", timeout=60)
    except ColabError:
        return None
    balance = re.search(r"Current balance: ([\d.]+)", out)
    rate = re.search(r"Usage rate: ([\d.]+)/hr", out)
    return {"balance": float(balance[1]), "rate": float(rate[1])} if not rc and balance and rate else None


def strays(before: list[str]) -> list[dict[str, str]]:
    """Sessions with no name on this machine that were not open ``before``: one of them may be a session OpenTrain
    asked for and never got the answer about, or a notebook the person opened in the meantime."""
    return [s for s in sessions() if s["name"] == "?" and s["endpoint"] not in before]


def stop_session(name: str, endpoint: str | None = None, before: list[str] | None = None, *,
                 retries: int = 2) -> tuple[bool, str]:
    """Stop one session, by its name or else its endpoint. Never ``--all``: the person's own notebooks run there.
    ``before``: what was open when a session was asked for whose start was never confirmed. Colab not knowing the name
    is then no proof, and a session that appeared since is reported, not stopped: it may be the person's notebook."""
    last = ""
    for attempt in range(retries + 1):
        try:
            for ref in filter(None, (name, endpoint)):
                rc, out = colab("stop", "-s", ref)
                if rc == 0 and "Session terminated" in out:
                    return True, f"Colab session {name} stopped"
                last = _last(out)
                if "not found" not in last:
                    break
            else:
                if endpoint is None and before is not None and (found := strays(before)):
                    refs = " or ".join(s["endpoint"] for s in found)
                    return False, (f"Colab did not confirm the session this run asked for, and {refs} has appeared since. "
                                   f"If it is not a notebook of yours, stop it: colab stop -s {found[0]['endpoint']}")
                return True, f"Colab session {name} is gone"
        except ColabError as exc:
            last = str(exc)
        if attempt < retries:
            time.sleep(3 * (attempt + 1))
    return False, f"could not stop Colab session {name}: {last}"


# ---------------------------------------------------------------- GPUs and prices


def _job_gpus(spec: TrainSpec) -> list[str]:
    """The GPUs to ask Colab for: the ones named, else each that holds the run (``hardware.train_memory``)."""
    from opentrain.recipes import hardware
    from opentrain.recipes.backends.modal_backend import _seq_tokens

    if g := spec.extra.get("gpu"):
        chosen = list(g) if isinstance(g, (list, tuple)) else [g]
        if unknown := [x for x in chosen if x not in GPUS]:
            raise ValueError(f"Colab has no {', '.join(unknown)} (it trains on one of {', '.join(GPUS)})")
        return chosen
    need = hardware.train_memory(spec.base_model, spec.method, spec.extra.get("teacher") if spec.method == "opd" else None,
                                 spec.max_tokens, _seq_tokens(spec))
    return hardware.by_peak([x for x in GPUS if hardware.train_fits(x, need)]) or ["G4"]


def _rate(gpu: str) -> float:
    """$/s of a session with ``gpu`` at the last unit rates seen."""
    return UNITS[gpu] * USD_PER_UNIT / 3600


def samples_with_vllm(spec: TrainSpec, gpu: str) -> bool:
    """Whether the run samples with vLLM. Not on a T4: vLLM needs bf16 there, which that GPU lacks."""
    return spec.method != "sft" and gpu != "T4" and not spec.extra.get("no_vllm")


def quote(spec: TrainSpec, smoke: dict[str, Any] | None = None) -> dict[str, Any]:
    """Minutes and dollars on each Colab GPU that holds the run, and the compute units behind them."""
    from opentrain.recipes import hardware
    from opentrain.recipes.backends import modal_backend

    gpus = _job_gpus(spec)
    q = modal_backend.quote(spec, smoke, gpus=gpus, price=_rate, extra_setup_s=120 if spec.method == "sft" else 300,
                            trainer="colab")
    units = round(q["usd"] / USD_PER_UNIT, 1)
    q["colab_units"] = units
    q["note"] += (f" Colab bills compute units: about {units:g} here, at the last rates seen ("
                  + ", ".join(f"{g} {UNITS[g]:g}/h" for g in q["gpus"]) + "); dollars are Google's pay-as-you-go price, "
                  "and units that come with a plan are already paid for. Which GPUs a plan gets is up to Colab: the "
                  "next one is tried when it refuses.")
    need = q["memory"]["trainer_gb"] + q["memory"]["sampler_gb"]
    if not spec.extra.get("gpu") and need > hardware.MEMORY_GB["G4"] * 0.95:
        q["warning"] = (f"the memory estimate (~{need:.0f} GB) is more than Colab's biggest GPU holds, so it may run out "
                        "of memory; a smoke run measures it")
        q["note"] += f" Warning: {q['warning']}."
    return q


def max_hours() -> float:
    """How long one run may hold a session. Colab ends one after 12 hours (24 on Pro+)."""
    try:
        return max(0.1, float(os.environ.get("OPENTRAIN_COLAB_MAX_HOURS") or 12))
    except ValueError:
        return 12.0


# ---------------------------------------------------------------- the backend

_seen: dict[str, Any] = {}


class ColabBackend:
    name = "colab"

    def __init__(self, state: Path):
        self.store = JobStore(state)
        self.state = Path(state)

    def available(self) -> tuple[bool, str]:
        """Installed and signed in. The sign-in is asked of the CLI (a listing call), so its answer is kept: an
        hour when it is good, a few seconds when it is not."""
        if sys.platform == "win32":
            return False, "Google's Colab command line runs on macOS and Linux only"
        path = cli()
        if not path:
            return False, f"install Google's Colab command line: {INSTALL}"
        hit = _seen.get(path)
        if hit and time.time() - hit[0] < (3600 if hit[1][0] else 15):
            return hit[1]
        try:
            sessions(timeout=20)
            got = True, "ready: Colab GPUs on your Google plan's compute units (sft, rejection, opd, rl)"
        except ColabError as exc:
            got = False, str(exc)
        _seen[path] = (time.time(), got)
        return got

    def estimate(self, spec: TrainSpec) -> float:
        return self.quote(spec)["usd"]

    def quote(self, spec: TrainSpec, smoke: dict[str, Any] | None = None) -> dict[str, Any]:
        check("colab", spec)
        return quote(spec, smoke)

    def launch(self, spec: TrainSpec) -> str:
        check("colab", spec)
        ok, why = self.available()
        if not ok:
            raise RuntimeError(f"colab backend unavailable: {why}")
        if not Path(spec.data).is_file():
            raise FileNotFoundError(f"training data {spec.data} does not exist")
        gpus = _job_gpus(spec)
        if not spec.extra.get("gpu"):  # nobody chose: in the quote's order
            gpus = list(spec.extra.get("gpu_order") or self.quote(spec)["gpus"])
        job = self.store.new(self.name, spec, detail=f"asking Colab for a GPU ({gpus[0]})", gpu=gpus)
        self.store.spawn("opentrain.recipes.backends.colab_backend", job["job_id"])
        return job["job_id"]

    def status(self, job_id: str) -> JobStatus:
        return self.store.status(job_id)

    def cancel(self, job_id: str) -> None:
        """Ask the worker to stop the session. A worker that is gone cannot: stop it from here."""
        from opentrain.recipes.backends import pid_alive

        self.store.request_cancel(job_id)
        job = self.store.load(job_id)
        if job["state"] not in ("succeeded", "failed", "cancelled") and job.get("colab_session") \
                and not pid_alive(job.get("pid")):
            from opentrain.serve.gpus import release_job, write_release

            rec = release_job(job, log=lambda line: self.store.log(job["job_id"], line))
            write_release(self.store, job["job_id"], rec, state="cancelled",
                          detail="cancelled; the Colab session was stopped from here" if rec["state"] != "failed" else
                          f"cancelled, but {rec['evidence']}: it may still be using units (opentrain gpus --stop)")


# ---------------------------------------------------------------- the worker


REFUSED = ("Allocation refused", "Backend rejected accelerator")
"""What ``colab new`` says when Google answered no. Any other failure may have opened a session all the same."""


def open_session(name: str, gpus: list[str], *, before: list[str] | None = None, log=print,
                 cancelled=lambda: False) -> str:
    """Start the session ``name`` on the first of ``gpus`` Colab gives; which one. Raises with every refusal, and at
    once when Colab may have opened one without saying so: asking again could open a second."""
    refusals = []
    for gpu in gpus:
        if cancelled():
            raise ColabError("cancelled")
        rc, out = colab("new", "-s", name, "--gpu", *GPUS[gpu], timeout=600)
        if rc == 0 and "Session READY" in out:
            log(f"Colab session {name} is up ({gpu})")
            return gpu
        why = _last(out)
        if not any(x in out for x in REFUSED):
            busy = re.search(r"Backend returned HTTP 50[234]", out)
            if not busy or before is None or strays(before):
                raise ColabError(f"Colab did not say whether it opened a session: {why}")
        log(f"no {gpu}: {why}")
        refusals.append(f"{gpu}: {why}")
    raise ColabError("Colab gave no GPU: " + "; ".join(refusals))


def saved_session(name: str) -> dict[str, Any] | None:
    """What the CLI keeps about a session on this machine: its address and token, for ``restore_session``."""
    path = _restored.get(name) or Path.home() / ".config" / "colab-cli" / "sessions.json"
    try:
        return json.loads(path.read_text()).get(name)
    except (OSError, ValueError, AttributeError):
        return None


def restore_session(name: str, saved: dict[str, Any], tmp: Path) -> None:
    """Reach a session the CLI forgot while it is still up. ``colab exec`` drops its record on any 401 or 404, one a
    proxy answered in passing included, and no command takes a session back. The record goes in a file of this run's
    (``colab --config``), private and gone with the run; the person's own is left alone."""
    path = tmp / "sessions.json"
    path.touch(mode=0o600)
    path.write_text(json.dumps({name: {**saved, "running": None}}))
    _restored[name] = path


def _put(name: str, local: Path, remote: str, tries: int = 3) -> None:
    for i in range(tries):
        rc, out = colab("upload", "-s", name, str(local), remote, timeout=900)
        if rc == 0:
            return
        if i < tries - 1:
            time.sleep(5 * (i + 1))
    raise ColabError(f"could not upload to the Colab session: {_last(out)}")


def _exec(name: str, code: str, tmp: Path, timeout: float = 300) -> str:
    """Run a short cell and return what it printed. It is tried three times, so it must be safe to run again."""
    cell = tmp / "cell.py"
    cell.write_text(code)
    for attempt in range(3):
        rc, out = colab("exec", "-s", name, "-f", str(cell), "--timeout", "120", timeout=timeout)
        if rc == 0:
            return out
        time.sleep(5 * (attempt + 1))
    raise ColabError(f"a cell failed on Colab: {out[-1500:] or 'it said nothing'}")


def bundle(jid: str, spec: TrainSpec, rows: list[dict[str, Any]], gpu: str, seconds_left: float) -> bytes:
    """Everything the run needs, as one ``.tar.gz``: the trainer's files, ``job.json`` and ``colab.json``."""
    vllm = samples_with_vllm(spec, gpu)
    sent = spec_to_dict(spec)
    if spec.method != "sft" and not vllm:
        sent["extra"] = {**sent["extra"], "no_vllm": True}
    from opentrain.recipes.models import SERVE_VLLM

    env = {"HF_TOKEN": os.environ["HF_TOKEN"]} if os.environ.get("HF_TOKEN") else {}
    job = {"packages": [*([f"vllm=={SERVE_VLLM}"] if vllm else []), *PINS], "venv": vllm, "env": env,
           "seconds_left": seconds_left, "leave_after_s": LEAVE_S}
    files = {"colab_agent.py": HERE / "colab_agent.py", "gpu_train.py": HERE / "gpu_train.py",
             "algorithm.py": HERE / "algorithm.py", "defaults.py": HERE.parent / "defaults.py",
             "checkpoints.py": HERE / "checkpoints.py", "windows.py": HERE.parent / "data" / "windows.py",
             "graders.py": HERE.parents[1] / "evals" / "graders.py"}
    texts = {**{n: p.read_bytes() for n, p in files.items()}, "job.json": json.dumps({"spec": sent, "rows": rows}).encode(),
             "colab.json": json.dumps(job).encode()}
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for n, raw in texts.items():
            info = tarfile.TarInfo(n)
            info.size, info.mode = len(raw), 0o600
            t.addfile(info, io.BytesIO(raw))
    return buf.getvalue()


def send(name: str, folder: str, raw: bytes, tmp: Path, cancelled=lambda: False) -> None:
    """Upload ``raw`` in parts and unpack it into ``folder`` on the VM."""
    stem = folder.rsplit("/", 1)[-1]
    n = 0
    for at in range(0, len(raw), PART):
        if cancelled():
            raise ColabError("cancelled")
        part = tmp / f"{stem}.{n:04d}"
        part.touch(mode=0o600)
        part.write_bytes(raw[at:at + PART])
        _put(name, part, f"{VM}/{part.name}")
        part.unlink()
        n += 1
    out = _exec(name, f"""
import io, os, tarfile
_parts = [f"{VM}/{stem}.{{i:04d}}" for i in range({n})]
_done = {folder!r} + "/unpacked"
if not os.path.exists(_done):
    _raw = b"".join(open(p, "rb").read() for p in _parts)
    os.makedirs({folder!r}, mode=0o700, exist_ok=True)
    tarfile.open(fileobj=io.BytesIO(_raw)).extractall({folder!r}, filter="data")
    open(_done, "w").write(str(len(_raw)))
    [os.remove(p) for p in _parts]
print("{MARK} unpacked", open(_done).read())
""", tmp)
    if f"{MARK} unpacked {len(raw)}" not in out:
        raise ColabError(f"the upload did not arrive whole: {out[-300:]}")


def parse(line: str) -> tuple[int, dict[str, Any]] | None:
    """An event line of ``colab_agent.follow``; None for anything else the CLI or the kernel prints."""
    bits = line.strip().split(" ", 2)
    if len(bits) != 3 or bits[0] != MARK or not bits[1].isdigit():
        return None
    try:
        ev = json.loads(bits[2])
    except ValueError:
        return None
    return (int(bits[1]), ev) if isinstance(ev, dict) and "event" in ev else None


def follow(name: str, folder: str, tmp: Path, *, endpoint: str | None = None, cancelled, log,
           offline_s: float = 6 * 3600, tick=lambda: None):
    """Yield the run's events, each once, until it is over. A dropped connection is made again from the last event
    seen; ``offline_s`` without one ends the wait (time this machine slept is not counted). Ends the CLI process on every way out."""
    after, turn, heard = 0, 0, time.monotonic()  # stands still while the machine sleeps
    saved = saved_session(name)
    while True:
        turn += 1
        cell = tmp / "follow.py"
        cell.write_text(f"import sys\nsys.path.insert(0, {folder!r})\nimport colab_agent\n"
                        f"colab_agent.start({folder!r})\ncolab_agent.follow({folder!r}, {str(turn)!r}, {after})\n")
        who = tmp / "follower"
        who.write_text(str(turn))
        lines: queue.Queue[str | None] = queue.Queue()
        said: list[str] = []
        proc = None
        try:
            try:
                _put(name, who, f"{folder}/follower", tries=1)  # ends the cell of a connection that dropped
                proc = subprocess.Popen(_argv(["exec", "-s", name, "-f", str(cell), "--timeout", "120"]),
                                        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True, errors="replace")

                def read(p=proc, q=lines) -> None:
                    for ln in p.stdout:
                        q.put(ln)
                    q.put(None)

                threading.Thread(target=read, daemon=True).start()
            except ColabError as exc:
                said.append(str(exc))
                lines.put(None)
            while True:
                if cancelled():
                    return
                tick()
                try:
                    line = lines.get(timeout=2)
                except queue.Empty:
                    continue
                if line is None:
                    break
                if line.startswith(MARK):
                    heard = time.monotonic()
                    saved = saved_session(name) or saved
                elif line.strip():
                    said = (said + [line.strip()])[-5:]
                got = parse(line)
                if got and got[0] > after:
                    after = got[0]
                    yield got[1]
                    if got[1]["event"] in ("packed", "error"):
                        return
        finally:
            if proc and proc.poll() is None:
                proc.kill()
            if proc:
                proc.wait()
        if _gone(name, endpoint, saved, tmp):
            raise ColabError("Colab ended the session before the run was done (its time limit, its units ran out, or "
                             "it was stopped from elsewhere)")
        if time.monotonic() - heard > offline_s:
            raise ColabError(f"no connection to the Colab session for {offline_s / 3600:.0f} h: {' '.join(said)[-300:]}")
        log(f"lost the connection to Colab ({(said or ['no reason given'])[-1][:160]}); connecting again")
        for _ in range(min(60, 5 * turn)):
            if cancelled():
                return
            time.sleep(1)


def _gone(name: str, endpoint: str | None, saved: dict[str, Any] | None, tmp: Path) -> bool:
    """Whether the session is off Google's own list. Being offline or signed out is not that, and neither is a
    session the CLI forgot: it is on the list by its endpoint, and its record is put back."""
    try:
        up = sessions()
    except ColabError:
        return False
    if any(s["name"] == name for s in up):
        return False
    if endpoint and any(s["endpoint"] == endpoint for s in up):
        if saved:
            restore_session(name, saved, tmp)
        return False
    return True


FETCH_S = 50 * 60
"""How long to keep trying for one part of a finished adapter, under the hour its VM waits (``LEAVE_S``)."""
LEAVE_S = 3600
"""How long a VM waits after training, from the last part collected, before it gives itself back."""


def fetch(name: str, folder: str, parts: list[dict[str, Any]], dest: Path, tmp: Path, *, endpoint: str | None = None,
          cancelled=lambda: False, log=lambda line: None) -> int:
    """Download the packed adapter into ``dest``, each part checked against its checksum. Bytes. The VM has the only
    copy, so a lost connection is waited out; each part tells the VM to wait on (``lease``)."""
    import hashlib

    whole, lease = tmp / "adapter.tar.gz", tmp / "lease"
    lease.write_text("collecting")
    saved = saved_session(name)
    with whole.open("wb") as f:
        for p in parts:
            part = tmp / Path(p["name"]).name
            t0, tries = time.monotonic(), 0
            while True:
                if cancelled():
                    raise ColabError("cancelled")
                try:
                    rc, out = colab("download", "-s", name, f"{folder}/{part.name}", str(part), timeout=900)
                    if rc == 0 and part.is_file() and hashlib.sha256(part.read_bytes()).hexdigest() == p["sha256"]:
                        break
                    why = _last(out) if rc else "it did not arrive whole"
                except ColabError as exc:
                    why = str(exc)
                if _gone(name, endpoint, saved, tmp):
                    raise ColabError(f"Colab ended the session before the adapter was downloaded: {why}")
                if time.monotonic() - t0 > FETCH_S:
                    raise ColabError(f"could not download the adapter: {why}")
                if not tries:
                    log(f"the adapter's download stopped ({why[:160]}); trying again")
                tries += 1
                time.sleep(min(30, 5 * tries))
            f.write(part.read_bytes())
            part.unlink()
            with contextlib.suppress(ColabError):
                colab("upload", "-s", name, str(lease), f"{folder}/lease", timeout=60)
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(whole) as t:
        t.extractall(dest, filter="data")
    size = whole.stat().st_size
    whole.unlink()
    if not (dest / "adapter_config.json").is_file():
        raise ColabError(f"the adapter that came back has no adapter_config.json ({dest})")
    return size


class Meter:
    """What the session has cost so far. Colab reports a rate for the whole account, so this session's is what it
    rose by when the session started, read once: a notebook opened later is not this run's. Until Colab reports
    one, the last rate seen for the GPU."""

    def __init__(self, gpu: str, before: dict[str, float] | None):
        self.before, self.t0, self.read_at, self.every = before, time.time(), 0.0, 60.0
        self.rate, self.reported = UNITS[gpu], False
        self.balance = (before or {}).get("balance")
        self.check()

    def check(self) -> None:
        if self.reported or time.time() - self.read_at < self.every:
            return
        self.every = 60.0 if not self.read_at else min(1800.0, self.every * 2)
        self.read_at = time.time()
        now = usage()
        if now and self.before and now["rate"] > self.before["rate"]:
            self.rate, self.reported = round(now["rate"] - self.before["rate"], 2), True
        elif now and self.balance == 0 and now["rate"] == 0:
            self.rate, self.reported = 0.0, True  # a free session: no units behind it and none used

    @property
    def units(self) -> float:
        return (time.time() - self.t0) / 3600 * self.rate

    @property
    def usd(self) -> float:
        return round(self.units * USD_PER_UNIT, 4)

    def seconds_left(self) -> float:
        """Until the session's time limit, or until the units run out, with a margin to save the adapter in."""
        left = max_hours() * 3600 - (time.time() - self.t0)
        spends = self.rate + (self.before or {}).get("rate", 0.0)  # other open notebooks use the same balance
        if self.balance and spends:
            left = min(left, self.balance / spends * 3600 * 0.95)
        return max(60.0, left)


def run(store: JobStore, job: dict[str, Any]) -> None:
    from opentrain.recipes.backends.modal_backend import _rows, prompt_completion, sft_row, template_rows
    from opentrain.serve.gpus import record_release, release_record, remember

    jid = job["job_id"]
    spec = spec_from_dict(job["spec"])
    rows = [sft_row(r) if spec.method == "sft" else prompt_completion(r) for r in template_rows(spec, _rows(spec.data))]
    gpus = job.get("gpu") or ["T4"]
    name = f"opentrain-{jid}"
    folder = f"{VM}/{name}"

    def log(line: str) -> None:
        store.log(jid, line)

    def cancelled() -> bool:
        return store.cancel_requested(jid)

    log(f"{len(rows)} examples; {spec.method} on {spec.base_model}; LoRA rank {spec.lora_rank}; GPU {' or '.join(gpus)}")
    before = usage()
    if before:
        log(f"Colab balance: {before['balance']:g} compute units")
    endpoint = None
    open_before: list[str] | None = [s["endpoint"] for s in sessions()]
    # recorded before it is asked for: a worker that dies while Colab answers leaves a name to stop
    remember("colab", "training", name, name=name, job_id=jid, state_dir=str(store.root.parent), before=open_before)
    store.update(jid, colab_session=name, colab_before=open_before, release=release_record("pending", f"Colab session {name} is held by this run "
                                                                 "until it ends"))
    try:
        with tempfile.TemporaryDirectory(prefix="opentrain-colab-") as d:
            tmp = Path(d)
            gpu = open_session(name, gpus, before=open_before, log=log, cancelled=cancelled)
            open_before = None  # it has a name here now: Colab not knowing that name means it is over
            meter = Meter(gpu, before)
            endpoint = next((s["endpoint"] for s in sessions() if s["name"] == name), None)
            per_h = round(meter.rate * USD_PER_UNIT, 4)
            remember("colab", "training", name, name=name, job_id=jid, state_dir=str(store.root.parent),
                     endpoint=endpoint, usd_per_hour=per_h)
            store.update(jid, colab_endpoint=endpoint, colab_before=None, detail=f"sending the data to Colab ({gpu})")
            log(f"{gpu} uses {meter.rate:g} compute units an hour ("
                + ("as Colab reports it" if meter.reported else "the last rate seen; Colab has not reported one yet") + ")")
            left = meter.seconds_left()
            if left < max_hours() * 3600 * 0.9:
                log(f"the balance lasts about {left / 3600:.1f} h on this GPU: training saves and stops before that")
            send(name, folder, bundle(jid, spec, rows, gpu, left), tmp, cancelled)
            _follow_run(store, job, spec, meter, gpu, follow(name, folder, tmp, endpoint=endpoint, cancelled=cancelled,
                                                             log=log, tick=meter.check), name, folder, tmp, endpoint)
            if store.load(jid)["state"] not in ("succeeded", "failed"):
                log("cancelled; stopping the Colab session")
                store.update(jid, state="cancelled", cost_usd=meter.usd, detail="cancelled; no adapter saved")
    except ColabError:
        if not cancelled():
            raise
        store.update(jid, state="cancelled", detail="cancelled; no adapter saved")
    finally:
        from opentrain.serve.gpus import forget

        _restored.pop(name, None)  # its file went with the temporary folder
        ok, msg = stop_session(name, endpoint, open_before)
        if ok:
            forget(name)
        log(("GPU released: " + msg) if ok else f"{msg}. It may still be using units: run `opentrain gpus --stop`")
        record_release(store, jid, name, release_record("released" if ok else "failed", msg))


def _follow_run(store: JobStore, job: dict[str, Any], spec: TrainSpec, meter: Meter, gpu: str, events: Any, name: str,
                folder: str, tmp: Path, endpoint: str | None) -> None:
    """Write the run's events on the job, and fetch the adapter when it is packed."""
    from opentrain.recipes.backends.algorithm import metrics_of
    from opentrain.recipes.backends.checkpoints import cap_note, saved_note
    from opentrain.recipes.backends.modal_backend import partial_run
    from opentrain.recipes.backends.runtime import fold

    jid = job["job_id"]

    def log(line: str) -> None:
        store.log(jid, line)

    done: dict[str, Any] = {}
    for ev in events:
        kind = ev["event"]
        if kind in ("started", "step", "settings", "notice"):
            store.update_with(jid, lambda j, ev=ev: {"runtime": fold(j.get("runtime") or {}, ev, gpu=gpu,
                                                                     usd_per_hour=round(meter.rate * USD_PER_UNIT, 4))})
        if kind == "notice":
            log(f"notice: {ev.get('text')}")
        elif kind == "step":
            total = ev["total"] or 1
            extra = {k: ev[k] for k in ("reward", "kl") if k in ev}
            shown = (f" · reward {ev['reward']:.0%}" if "reward" in ev else "") + (
                f" · kl {ev['kl']:.3f}" if "kl" in ev else "")
            store.update(jid, progress=round(ev["step"] / total, 4), loss=ev["loss"], cost_usd=meter.usd,
                         detail=f"step {ev['step']}/{total} · loss {ev['loss']:.3f}{shown} · {gpu} on Colab",
                         **extra, metrics=metrics_of(ev))
            log(f"step {ev['step']}/{total} loss {ev['loss']:.4f}" + "".join(f" {k}={v}" for k, v in extra.items()))
        elif kind == "log":
            log(ev["note"])
            store.update(jid, detail=f"{ev['note']} · {gpu} on Colab", cost_usd=meter.usd)
        elif kind == "checkpoint":  # on the VM's disk, which goes with the session: not something to resume from
            log(f"{saved_note(ev['step']).split(' · ')[0]} on the Colab VM, until the session ends")
            store.update(jid, cost_usd=meter.usd)
        elif kind == "error":
            if ev.get("trace"):
                log(ev["trace"])
            store.update(jid, cost_usd=meter.usd)
            raise RuntimeError(ev["error"])
        elif kind == "done":
            done = ev
            store.update(jid, detail="trained; packing the adapter", cost_usd=meter.usd)
        elif kind == "packed":
            dest = store.root.parent / "models" / jid / "adapter"
            size = fetch(name, folder, ev["parts"], dest, tmp, endpoint=endpoint, log=log,
                         cancelled=lambda: store.cancel_requested(jid))
            log(f"adapter downloaded: {dest} ({size // 1024} KB)")
            from opentrain.recipes.backends.adapter_names import align

            try:
                layers = align(dest, spec.base_model)
            except Exception as exc:  # noqa: BLE001 - a check, never a reason to lose the adapter
                layers = {"ok": None, "note": f"the adapter's layer names were not checked ({exc})"}
            log(layers["note"])
            clock = (store.load(jid).get("runtime") or {}).get("clock") or {}
            part = partial_run(done, {"last_step": (clock.get("last") or [0, 0])[1], "total_steps": clock.get("total")})
            patch: dict[str, Any] = {"rounds": done["rounds"]} if done.get("rounds") else {}
            if part:
                patch["partial"] = {k: part[k] for k in ("step", "of", "why")}
            said = f"{cap_note(done.get('step') or 0)} · " if done.get("stopped_at_cap") else ""
            warn = f"Warning: {layers['note']} · " if layers.get("ok") is False else ""
            store.update(jid, state="succeeded", progress=part["progress"] if part else 1.0, checkpoint=str(dest),
                         cost_usd=meter.usd, colab_units=round(meter.units, 2), adapter_rank=spec.lora_rank,
                         adapter_layers=layers, **patch,
                         detail=f"{warn}{said}done in {(time.time() - meter.t0) / 60:.1f} min on {gpu} · "
                                f"{meter.units:.2f} Colab units (${meter.usd:.2f} at pay-as-you-go); adapter at {dest}")


if __name__ == "__main__":
    raise SystemExit(worker_main(sys.argv[1:], run))
