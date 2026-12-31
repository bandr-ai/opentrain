"""Run a trained version on this machine: its LoRA adapter merged into the base model (a version that is a whole
model already is taken as it is), converted for a local runtime, and served OpenAI-compatible.

    opentrain model export v3 --as gguf     # merged, as one GGUF file (llama.cpp, Ollama, LM Studio)
    opentrain model export v3 --as mlx      # merged, as an MLX folder (Apple silicon)
    opentrain model export v3 --as merged   # merged Hugging Face safetensors
    opentrain model run v3                  # the right one for this machine, started as a local server

Formats, each built from the one before it and kept in ``.opentrain/models/local/<version>/``:

- ``adapter``: the PEFT files, from wherever the version was trained (``data.export.export_weights``).
- ``merged``: base weights plus the adapter (``merge_lora.py``: a tensor-level merge, so any architecture,
  vision-language checkpoints included). The adapter's own tokenizer and chat template win over the base's,
  since training rendered with them.
- ``mlx``: ``mlx_lm.convert`` of the merged folder; ``quant`` (4 or 8 bits) quantizes.
- ``gguf``: llama.cpp's ``convert_hf_to_gguf.py`` (pinned ``LLAMA_CPP``) of the merged folder, with the chat
  template embedded; ``quant`` is the converter's ``--outtype`` (``q8_0`` default, ``bf16``, ``f16``).

Every heavy tool runs under ``uv run --no-project --with ...`` in an environment of its own (as the Fireworks
SDK does), so OpenTrain's own environment installs nothing for this.

Runtimes for ``run``: ``mlx`` (``mlx_lm.server``; the default on Apple silicon), ``ollama`` (``ollama create``
from the GGUF; needs Ollama installed), ``llama.cpp`` (``llama-server --jinja`` from the GGUF; needs it on
PATH), ``vllm`` (the unmerged adapter with ``--enable-lora``, as on Modal; needs vLLM on PATH). Each server is
asked with the thinking setting the version was trained with, and its address is recorded in the version's
``serving["local"]``; ``opentrain gpus`` lists it and ``--stop`` stops it.
"""

from __future__ import annotations

import contextlib
import json
import os
import platform
import queue
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

FORMATS = ("adapter", "merged", "mlx", "gguf")
RUNTIMES = ("mlx", "ollama", "llama.cpp", "vllm")
PYTHON = "3.12"
LLAMA_CPP = "b13565"
"""The llama.cpp release whose GGUF converter is used (2026-12-21; knows Qwen3.5, Qwen3.6, Qwen4)."""
MLX_LM = "mlx-lm==0.32.2"
MERGE_DEPS = ("torch", "safetensors", "numpy", "huggingface_hub")
GGUF_DEPS = ("torch", "numpy", "sentencepiece", "transformers>=5", "protobuf", "safetensors", "tqdm", "pyyaml",
             "requests")
"""The converter's own pins name transformers 4.57, which cannot read Qwen3.5's tokenizer: newer one here."""
PORT = 8400


class LocalError(RuntimeError):
    """Why a version cannot be exported or run here, and what to do."""


def folder(state: Path, version: str) -> Path:
    return Path(state) / "models" / "local" / version


def _uv(deps: tuple[str, ...] | list[str]) -> list[str]:
    uv = shutil.which("uv")
    if not uv:
        raise LocalError("running a model locally needs uv on PATH (https://docs.astral.sh/uv/): the merge and the "
                         "converters run in environments of their own through it")
    cmd = [uv, "run", "--quiet", "--no-project", "--python", PYTHON]
    for d in deps:
        cmd += ["--with", d]
    return cmd


def _run(cmd: list[str], what: str, log: Path) -> str:
    """Run a step, its output appended to ``log``; the last lines go in the error when it fails."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as fh:
        fh.write(f"\n$ {' '.join(cmd)}\n")
        fh.flush()
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, stdin=subprocess.DEVNULL)
        fh.write(p.stdout)
    if p.returncode:
        tail = "\n".join(p.stdout.strip().splitlines()[-8:])
        raise LocalError(f"{what} failed (exit {p.returncode}); full log in {log}:\n{tail}")
    return p.stdout


def _version(state: Path, version: str):
    from opentrain.evals.registry import Registry, RegistryError

    try:
        v = Registry(Path(state)).get(version)
    except RegistryError as exc:
        raise LocalError(str(exc)) from None
    if v.is_prompt:
        raise LocalError(f"{v.version} is a prompt version: it has no weights of its own; run the model it wraps")
    return v


def _key(*parts: Any) -> str:
    """A fingerprint of what an artifact is built from: a step is reused only while its inputs are the same."""
    import hashlib

    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:20]


def _marker(path: Path) -> Path:
    return path / ".done" if path.is_dir() else path.with_name(path.name + ".done")


def _fresh(path: Path, key: str) -> bool:
    """Built, and built from the same inputs (a retrained checkpoint, another base or tool version rebuilds)."""
    if not path.exists():
        return False
    try:
        return json.loads(_marker(path).read_text()).get("key") == key
    except (OSError, ValueError):
        return False


def _publish(staged: Path, final: Path, key: str, info: dict[str, Any]) -> Path:
    """Move a finished build into place, then mark it: an interrupted build is never taken for a finished one."""
    if final.exists():
        shutil.rmtree(final) if final.is_dir() else final.unlink()
    _marker(final).unlink(missing_ok=True)
    staged.rename(final)
    _marker(final).write_text(json.dumps({"key": key, **info}) + "\n")
    return final


@contextmanager
def _staging(final: Path) -> Iterator[Path]:
    """A staging path of this build's own (two builds of one version at once never write into each other), removed
    when the build ends: a finished build has moved it into place, a failed one leaves nothing behind."""
    tmp = final.with_name(f"{final.name}.partial-{os.getpid()}-{time.time_ns()}")
    try:
        yield tmp
    finally:
        if tmp.is_dir():
            shutil.rmtree(tmp, ignore_errors=True)
        elif tmp.exists():
            tmp.unlink(missing_ok=True)


def _source_key(v) -> str:
    """The checkpoint as it is now: its pointer, and for a folder on this machine its files' sizes and times (an
    adapter overwritten in place is a new adapter)."""
    ck = v.checkpoint or ""
    files = []
    if Path(ck).is_dir():
        files = sorted((str(f.relative_to(ck)), f.stat().st_size, f.stat().st_mtime_ns) for f in Path(ck).rglob("*")
                       if f.is_file() and "checkpoints" not in f.relative_to(ck).parts)
    return _key(ck, v.base_model, files)


def _merge_key(v) -> str:
    """The checkpoint, and the merge code and its packages: a fixed merge rebuilds what the old one made."""
    return _key(_source_key(v), Path(__file__).with_name("merge_lora.py").read_text(), MERGE_DEPS)


def adapter(state: Path, version: str) -> Path:
    v = _version(state, version)
    if v.is_whole:
        raise LocalError(f"{v.version} is a whole model, with no adapter of its own: export it as merged, mlx or gguf")
    return _fetched(state, v, "adapter", "adapter_model")


def _fetched(state: Path, v, name: str, weights: str) -> Path:
    """The version's own files, from where they are, in its ``name`` folder here."""
    from opentrain.data.export import export_weights

    out = folder(state, v.version) / name
    key = _source_key(v)
    if _fresh(out, key):
        return out
    with _staging(out) as tmp:
        try:
            res = export_weights(Path(state), v.version, tmp)
        except ValueError as exc:
            raise LocalError(str(exc)) from None
        except ImportError as exc:
            from opentrain.install import add_extra

            raise LocalError(f"downloading {v.version}'s weights needs {exc.name or 'its SDK'}: "
                             f"{add_extra('modal')}") from None
        got = Path(res["folder"])
        if not any(got.glob(f"{weights}*.safetensors")) and not any(got.glob(f"{weights}*.bin")):
            raise LocalError(f"{v.version}'s folder at {v.checkpoint} has a config but no weights "
                             f"({weights or 'model'}.safetensors): the download is incomplete or the run saved none")
        return _publish(got, out, key, {"from": v.checkpoint})


def merged(state: Path, version: str) -> Path:
    """The version's full weights: its adapter merged into the base, or the whole model it already is (a folder on
    this machine is used where it is, never copied)."""
    from opentrain.data.export import shared_outer

    v = _version(state, version)
    if v.is_whole:
        return Path(v.checkpoint) if Path(v.checkpoint).is_dir() else _fetched(state, v, "merged", "")
    out = folder(state, v.version) / "merged"
    key = _merge_key(v)
    if _fresh(out, key):
        return out
    ad = adapter(state, v.version)
    if shared_outer(ad):
        raise LocalError(f"{v.version}'s adapter keeps its experts in Fireworks' shared-outer layout, which the merge "
                         "would drop: export it with --as adapter, and serve it where that layout loads")
    with _staging(out) as tmp:
        script = Path(__file__).with_name("merge_lora.py")
        log = folder(state, v.version) / "export.log"
        said = _run([*_uv(MERGE_DEPS), "python", str(script), str(ad), v.base_model, str(tmp)],
                    f"merging {v.version}'s adapter into {v.base_model}", log)
        last = json.loads((said.strip().splitlines() or ["{}"])[-1])
        last.pop("out", None)  # the staging folder it was written to
        return _publish(tmp, out, key, {"base_model": v.base_model, **last})


def _mlx_bits(quant: str | int | None) -> int | None:
    if quant in (None, ""):
        return None
    if str(quant) not in ("2", "3", "4", "5", "6", "8"):
        raise LocalError(f"MLX quantizes to 2, 3, 4, 5, 6 or 8 bits, not {quant!r}")
    return int(quant)


GGUF_TYPES = ("q8_0", "bf16", "f16", "f32", "auto")
OLLAMA_QUANTS = ("q4_K_M", "q4_K_S", "q5_K_M", "q5_K_S", "q6_K", "q3_K_M", "q3_K_S", "q4_0", "q4_1", "q5_0", "q5_1")
"""Ollama's ``create --quantize`` levels (docs.ollama.com/import), made from a bf16 GGUF."""
"""What llama.cpp's converter writes itself; K-quants (q4_K_M...) are made from a bf16 file by Ollama or llama-quantize."""


def mlx(state: Path, version: str, quant: str | int | None = None) -> Path:
    v = _version(state, version)
    bits = _mlx_bits(quant)
    out = folder(state, v.version) / (f"mlx-q{bits}" if bits else "mlx")
    key = _key(_merge_key(v), MLX_LM, bits)
    if _fresh(out, key):
        return out
    src = merged(state, v.version)
    with _staging(out) as tmp:
        cmd = [*_uv([MLX_LM]), "mlx_lm.convert", "--hf-path", str(src), "--mlx-path", str(tmp)]
        if bits:
            cmd += ["-q", "--q-bits", str(bits)]
        _run(cmd, f"converting {v.version} to MLX", folder(state, v.version) / "export.log")
        return _publish(tmp, out, key, {"quant": bits})


def llama_cpp_source() -> Path:
    """llama.cpp's converter at ``LLAMA_CPP``: the release's source, unpacked once into the user's data folder."""
    from opentrain.server.service import data_home

    home = data_home() / "llama.cpp" / LLAMA_CPP
    if (home / "convert_hf_to_gguf.py").is_file():
        return home
    url = f"https://github.com/ggml-org/llama.cpp/archive/refs/tags/{LLAMA_CPP}.tar.gz"
    home.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=home.parent) as tmp:
        tgz = Path(tmp) / "src.tar.gz"
        try:
            with urllib.request.urlopen(url, timeout=120) as r, tgz.open("wb") as fh:  # noqa: S310 - pinned GitHub URL
                shutil.copyfileobj(r, fh)
        except OSError as exc:
            raise LocalError(f"could not download llama.cpp's converter ({url}): {exc}") from None
        with tarfile.open(tgz) as tf:
            top = tf.getnames()[0].split("/")[0]
            keep = [m for m in tf.getmembers() if m.name.split("/")[1:2] and m.name.split("/")[1] in
                    ("convert_hf_to_gguf.py", "conversion", "gguf-py", "LICENSE")]
            tf.extractall(tmp, members=keep, filter="data")
        if home.exists():
            shutil.rmtree(home)
        (Path(tmp) / top).rename(home)
    return home


def gguf(state: Path, version: str, quant: str | None = None) -> Path:
    v = _version(state, version)
    outtype = (quant or "q8_0").lower()
    if outtype not in GGUF_TYPES:
        raise LocalError(f"the GGUF converter writes {', '.join(GGUF_TYPES)}, not {quant!r}; for a K-quant such as "
                         "q4_K_M run it with Ollama (`model run --runtime ollama --quant q4_K_M`)")
    out = folder(state, v.version) / f"{v.version}-{outtype}.gguf"
    key = _key(_merge_key(v), LLAMA_CPP, GGUF_DEPS, outtype)
    if _fresh(out, key):
        return out
    src = merged(state, v.version)
    conv = llama_cpp_source()
    with _staging(out) as tmp:
        _run([*_uv(GGUF_DEPS), "python", str(conv / "convert_hf_to_gguf.py"), str(src), "--outfile", str(tmp),
              "--outtype", outtype], f"converting {v.version} to GGUF ({outtype})", folder(state, v.version) / "export.log")
        return _publish(tmp, out, key, {"outtype": outtype, "llama_cpp": LLAMA_CPP})


def export(state: Path, version: str, fmt: str, *, quant: str | None = None, out: Path | None = None) -> dict[str, Any]:
    """Build ``fmt`` for a version (and what it is built from), and copy it to ``out`` when given. Nothing already
    at the destination is replaced."""
    if fmt not in FORMATS:
        raise LocalError(f"no format {fmt!r}: one of {', '.join(FORMATS)}")
    v = _version(state, version)
    if quant and fmt in ("adapter", "merged"):
        raise LocalError(f"--quant does not apply to {fmt}: it is the base's precision (quantize as mlx or gguf)")
    if fmt == "adapter":
        path = adapter(state, v.version)
    elif fmt == "merged":
        path = merged(state, v.version)
    elif fmt == "mlx":
        path = mlx(state, v.version, quant)
    else:
        path = gguf(state, v.version, quant)
    if out:
        dest = Path(out).expanduser().resolve() / f"{v.version}-{path.name}" if not path.name.startswith(v.version) \
            else Path(out).expanduser().resolve() / path.name
        if dest.resolve() != path.resolve():
            if dest.exists():
                raise LocalError(f"{dest} already exists: remove it or give another --out (nothing was replaced)")
            dest.parent.mkdir(parents=True, exist_ok=True)
            if path.is_dir():
                shutil.copytree(path, dest, ignore=shutil.ignore_patterns(".done", "checkpoints"))
            else:
                shutil.copyfile(path, dest)
            path = dest
    size = sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.is_dir() else path.stat().st_size
    return {"version": v.version, "format": fmt, "path": str(path), "base_model": v.base_model, "bytes": size}


# ---------------------------------------------------------------------------------------------------- running


def default_runtime() -> str:
    """What runs a model best here: MLX on Apple silicon, else vLLM, Ollama or llama.cpp, whichever is installed."""
    if sys.platform == "darwin" and platform.machine() == "arm64":
        return "mlx"
    for name, exe in (("vllm", "vllm"), ("ollama", "ollama"), ("llama.cpp", "llama-server")):
        if shutil.which(exe):
            return name
    raise LocalError("nothing here runs a model: install vLLM (Linux with an NVIDIA GPU), Ollama, or llama.cpp's "
                     "llama-server; or take the weights elsewhere with `opentrain model export <version> --as gguf`")


def _thinking(v) -> dict[str, Any]:
    from opentrain.recipes.models import chat_template_kwargs, version_thinking

    return chat_template_kwargs(v.base_model, version_thinking(v))


def _answers(base_url: str) -> list[str] | None:
    """The model ids a server at ``base_url`` lists, or None when nothing answers there."""
    try:
        with urllib.request.urlopen(f"{base_url}/models", timeout=5) as r:  # noqa: S310 - localhost
            return [str(m.get("id")) for m in (json.loads(r.read() or b"{}").get("data") or [])]
    except (OSError, ValueError):
        return None


def _port_busy(port: int) -> bool:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def _said(log: Path) -> str:
    """Why the server last started into ``log`` failed: what MLX's says when its model does not load, else its last lines."""
    text = log.read_text(errors="replace").rpartition("\n$ ")[2] if log.is_file() else ""
    _, died, why = text.rpartition("generation thread died: ")
    return why.partition("Traceback (most")[0].strip()[:600] if died else "\n".join(text.strip().splitlines()[-8:])


def _first_answer(base_url: str, model: str, log: Path, end: float, cancelled: Callable[[], bool] | None) -> None:
    """Until the server has answered one request. It holds the request while it downloads and loads the model, and
    refuses it when that fails."""
    got: queue.Queue[str | None] = queue.Queue()
    body = {"model": model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}
    req = urllib.request.Request(f"{base_url}/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})

    def ask() -> None:
        try:
            with urllib.request.urlopen(req, timeout=max(1.0, end - time.time())) as r:  # noqa: S310 - localhost
                r.read()
            got.put(None)
        except Exception as exc:  # noqa: BLE001 - urllib raises several unrelated types
            got.put(str(exc))

    threading.Thread(target=ask, daemon=True).start()
    while time.time() < end:
        if cancelled and cancelled():
            raise LocalError("cancelled")
        try:
            why = got.get(timeout=0.5)
        except queue.Empty:
            continue
        if why is None:
            return
        raise LocalError(f"{model} did not load ({why}); log {log}:\n{_said(log)}")
    raise LocalError(f"{model} did not load in time; log {log}")


def _wait(base_url: str, model: str, proc: subprocess.Popen | None, log: Path, timeout: float = 600,
          cancelled: Callable[[], bool] | None = None, ask: bool = False) -> None:
    """Until the server started here lists ``model``; it exiting first, or another model answering, is an error.
    ``ask``: until it has answered instead. MLX's server lists the sharded models in the Hugging Face cache, whatever
    it loaded: one with a single weights file is never listed, and one still downloading already is."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cancelled and cancelled():
            raise LocalError("cancelled")
        if proc is not None and proc.poll() is not None:
            raise LocalError(f"the local server exited ({proc.returncode}) before it answered; log {log}:\n{_said(log)}")
        ids = _answers(base_url)
        if ids is not None:
            if ask:
                return _first_answer(base_url, model, log, t0 + timeout, cancelled)
            if model in ids:
                return
            if ids and proc is None:
                raise LocalError(f"{base_url} lists {ids}, not {model!r}")
        time.sleep(1)
    raise LocalError(f"the local server did not answer for {model!r} at {base_url} within {int(timeout)} s; log {log}")


def _ours(pid: int, path: str) -> bool:
    """The process is still the server OpenTrain started (its command names the weights): a pid reused by another
    program is never signalled."""
    try:
        cmd = subprocess.run(["ps", "-ww", "-o", "command=", "-p", str(pid)], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return False
    return bool(cmd.strip()) and (not path or path in cmd)


def _kill_group(pid: int, grace: float = 10.0, collect: Callable[[], Any] = lambda: None) -> bool:
    """SIGTERM to the server's process group (the uv launcher and the server under it), then SIGKILL. ``collect``:
    collects the exit of a process this one started, which Linux counts as running until then."""
    import signal

    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return False
    t0 = time.time()
    while time.time() - t0 < grace:
        collect()
        try:
            os.killpg(pid, 0)
        except (ProcessLookupError, PermissionError):  # macOS: not permitted once only unreaped children are left
            return True
        time.sleep(0.2)
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    return True


def run(state: Path, version: str, runtime: str | None = None, *, port: int = PORT, quant: str | None = None,
        name: str | None = None) -> dict[str, Any]:
    """Start a local OpenAI-compatible server for a version and record it in ``serving["local"]``. Returns
    ``{"base_url", "model", "runtime", "pid"?, "note"?}``. A server this version already has here is stopped first."""
    from opentrain.evals.registry import Registry

    v = _version(state, version)
    rec, proc = _launch(state, version, runtime, port=port, quant=quant, name=name,
                        before=lambda: _replace_running(state, v.version))
    try:
        Registry(Path(state)).update(v.version, serving={**(v.serving or {}), "local": rec})
    except BaseException:  # not recorded: nothing it started stays up untracked
        if proc is not None:
            _signal(proc)
        raise
    return rec


def _launch(state: Path, version: str, runtime: str | None = None, *, port: int, quant: str | None = None,
            name: str | None = None, before: Callable[[], None] = lambda: None, tied: bool = False,
            cancelled: Callable[[], bool] | None = None) -> tuple[dict[str, Any], subprocess.Popen | None]:
    """Build what ``runtime`` needs, call ``before``, start the server and wait until it answers: its record and its
    process (None for Ollama, which has its own). ``tied``: it stops when this process does (``_spawn``)."""
    v = _version(state, version)
    runtime = runtime or default_runtime()
    if runtime not in RUNTIMES:
        raise LocalError(f"no runtime {runtime!r}: one of {', '.join(RUNTIMES)}")
    if quant and runtime == "vllm":
        raise LocalError("vLLM serves the adapter unmerged at the base's precision: --quant does not apply")
    if quant and runtime == "ollama" and quant.lower() not in GGUF_TYPES and quant not in OLLAMA_QUANTS:
        raise LocalError(f"Ollama quantizes to {', '.join(OLLAMA_QUANTS)} (or takes {', '.join(GGUF_TYPES)} as "
                         f"converted), not {quant!r}")
    logs = Path(state) / "serving"
    logs.mkdir(parents=True, exist_ok=True)
    log = logs / f"local-{v.version}.log"
    kw = _thinking(v)
    proc = None
    note = None
    model = name or f"opentrain-{v.version}"
    if runtime == "ollama":
        if not shutil.which("ollama"):
            raise LocalError("Ollama is not installed (https://ollama.com/download)")
        kquant = bool(quant) and quant.lower() not in GGUF_TYPES
        path = gguf(state, v.version, "bf16" if kquant else quant)
        modelfile = folder(state, v.version) / "Modelfile"
        modelfile.write_text(f"FROM {path}\n")
        cmd = ["ollama", "create", model, "-f", str(modelfile)] + (["--quantize", quant] if kquant else [])
        before()
        _run(cmd, f"loading {v.version} into Ollama", log)
        host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
        base_url = (host if host.startswith("http") else f"http://{host}") + "/v1"
        if kw:
            note = (f"Ollama decides thinking per request (\"think\": {str(kw.get('enable_thinking')).lower()} is how "
                    f"{v.version} was trained); a request that leaves it out gets Ollama's default")
        model = model if ":" in model else f"{model}:latest"
    else:
        own = (v.serving or {}).get("local") or {}
        if _port_busy(port) and not str(own.get("base_url", "")).startswith(f"http://127.0.0.1:{port}/"):
            # this version's own server is stopped just before the new one starts, so its port is not "in use"
            raise LocalError(f"port {port} is in use on this machine: give another with --port")
        if runtime == "mlx":
            path = mlx(state, v.version, quant)
            cmd = [*_uv([MLX_LM]), "mlx_lm.server", "--model", str(path), "--host", "127.0.0.1", "--port", str(port)]
            if kw:
                cmd += ["--chat-template-args", json.dumps(kw)]
            model = str(Path(path).resolve())  # mlx_lm.server lists and answers to the folder it loaded
        elif runtime == "llama.cpp":
            exe = shutil.which("llama-server")
            if not exe:
                raise LocalError("llama.cpp's llama-server is not on PATH (https://github.com/ggml-org/llama.cpp)")
            path = gguf(state, v.version, quant)
            cmd = [exe, "-m", str(path), "--jinja", "--host", "127.0.0.1", "--port", str(port), "--alias", model]
            if kw:
                cmd += ["--chat-template-kwargs", json.dumps(kw)]
        else:
            if not shutil.which("vllm"):
                raise LocalError("vLLM is not on PATH (Linux with an NVIDIA GPU: pip install vllm)")
            from opentrain.recipes.models import serve_command

            if v.is_whole:
                path = merged(state, v.version)
                cmd = serve_command(v.base_model, served_name=model, host="127.0.0.1", port=port)
                cmd[cmd.index(v.base_model)] = str(path)  # its base's parsers and context, its own weights
            else:
                path = adapter(state, v.version)
                rank = int((v.serving or {}).get("lora_rank") or json.loads(
                    (path / "adapter_config.json").read_text()).get("r") or 64)
                cmd = serve_command(v.base_model, adapters={model: (str(path), rank)}, host="127.0.0.1", port=port)
            if "--default-chat-template-kwargs" in cmd and kw:  # the version's setting, not the shared default
                cmd[cmd.index("--default-chat-template-kwargs") + 1] = json.dumps(kw)
        before()
        if _port_busy(port):
            raise LocalError(f"port {port} is in use on this machine: give another with --port")
        proc = _spawn(cmd, log, tied)
        base_url = f"http://127.0.0.1:{port}/v1"
    try:
        _wait(base_url, model, proc, log, cancelled=cancelled, ask=runtime == "mlx")
        rec = {"base_url": base_url, "model": model, "runtime": runtime, "path": str(path),
               **({"pid": proc.pid} if proc is not None else {}), **({"chat_template_kwargs": kw} if kw else {}),
               **({"note": note} if note else {})}
    except BaseException:  # failed or interrupted: nothing it started stays up untracked
        if proc is not None:  # the whole group: a launcher that exited can leave its server running
            _signal(proc)
        raise
    return rec, proc


def _spawn(cmd: list[str], log: Path, tied: bool = False) -> subprocess.Popen:
    """Start a server in a group of its own, writing to ``log``. ``tied``: under ``tied.py``, which stops it when this
    process ends, however it ends."""
    if tied:
        cmd = [sys.executable, "-I", str(Path(__file__).with_name("tied.py")), *cmd]
    with log.open("a") as fh:
        fh.write(f"\n$ {' '.join(cmd)}\n")
        fh.flush()
        return subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True,
                                stdin=subprocess.PIPE if tied else subprocess.DEVNULL)


def _signal(proc: subprocess.Popen) -> None:
    """``_kill_group`` for a server this process started: one that already died is no error."""
    proc.poll()  # collects its exit: macOS refuses to signal a group with only an uncollected process in it
    with contextlib.suppress(PermissionError):  # it died just now
        _kill_group(proc.pid, collect=proc.poll)


def _end(proc: subprocess.Popen) -> None:
    """Stop an eval's server and collect its exit: this process stays up long after the eval."""
    _signal(proc)
    if proc.stdin:
        proc.stdin.close()
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=5)


def _replace_running(state: Path, version: str) -> None:
    """Stop the server a version already has here, once the new one is ready to start (a run that fails before
    this point leaves the old server up)."""
    v = _version(state, version)
    if (v.serving or {}).get("local"):
        stop(state, version)


def stop(state: Path, version: str) -> bool:
    """Stop a version's local server, if OpenTrain started one (an Ollama model is unloaded; Ollama keeps it)."""
    from opentrain.evals.registry import Registry

    v = _version(state, version)
    rec = (v.serving or {}).get("local") or {}
    stopped = False
    if rec.get("runtime") == "ollama":
        if shutil.which("ollama"):
            p = subprocess.run(["ollama", "stop", rec.get("model", "")], capture_output=True, text=True, timeout=60)
            stopped = p.returncode == 0
    elif rec.get("pid"):
        pid = int(rec["pid"])
        try:
            os.killpg(pid, 0)
            alive = True
        except ProcessLookupError:
            alive = False
        except PermissionError:
            alive = True
        if alive:
            if not _ours(pid, rec.get("path") or ""):
                raise LocalError(f"pid {pid} is running but could not be confirmed as {v.version}'s server (its "
                                 "command does not name the weights): not signalled, and its record is kept; "
                                 "`opentrain gpus` lists what is running")
            try:
                stopped = _kill_group(pid)
            except PermissionError as exc:
                raise LocalError(f"could not stop pid {pid}: {exc}; its record is kept") from None
    Registry(Path(state)).update(v.version, serving={k: val for k, val in (v.serving or {}).items() if k != "local"})
    return stopped


# ------------------------------------------------------------------------------ the server an eval needs, while it runs

DOWNLOAD_SECONDS = 3600
"""How long an untrained model's server may take to answer: its first start downloads the weights."""

MLX_AT_ONCE = 4
"""Requests one MLX server is sent at once: it queues 5 new connections and resets the rest, which would lose rows."""

_scoring: dict[str, dict[str, Any] | None] = {}
"""The servers this process's evals started: ``{"base_url", "model", "users", "stop"}``, None while one starts or stops.
They are recorded nowhere else, so an eval never stops a server a person or another OpenTrain process uses."""
_changed = threading.Condition()  # held to read or change ``_scoring``, never while a server starts or stops
_turns: dict[str, threading.BoundedSemaphore] = {}


def _free_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _base_key(base: str, thinking: bool | None) -> str:
    """An untrained model's server is started with one thinking setting, so each setting has a server of its own."""
    from opentrain.recipes.models import chat_template_kwargs

    return f"local/{base} {json.dumps(chat_template_kwargs(base, thinking), sort_keys=True)}"


def _version_key(state: Path, version: str) -> str:
    return f"{Path(state).resolve()}:{version}"


def _endpoint(key: str):
    from opentrain.serve.serving import Endpoint

    up = _scoring.get(key)
    return Endpoint(base_url=up["base_url"], model=up["model"]) if up else None


def base_endpoint(base: str, thinking: bool | None = None):
    """Where ``local/<base>`` answers while something scores it (``scoring``), or ``LocalError``."""
    if ep := _endpoint(_base_key(base, thinking)):
        return ep
    raise LocalError(f"local/{base} answers while an eval scores it: run an eval of it")


def version_endpoint(state: Path, version: str):
    """The server an eval in this process started for a version (``scoring``), or None."""
    return _endpoint(_version_key(state, version))


def turn(base_url: str, mlx: bool = False):
    """Held while one request is out. Evals that share an MLX server share its ``MLX_AT_ONCE`` places. ``mlx``: the
    server is one, started by a person (``scoring`` knows its own)."""
    with _changed:
        if mlx:
            _turns.setdefault(base_url, threading.BoundedSemaphore(MLX_AT_ONCE))
        return _turns.get(base_url) or contextlib.nullcontext()


def _serve_base(state: Path, base: str, thinking: bool | None,
                cancelled: Callable[[], bool] | None) -> tuple[dict[str, Any], subprocess.Popen]:
    """Start a server here for an untrained open model, with the runtime and thinking setting a version gets."""
    from opentrain.recipes.models import chat_template_kwargs, serve_command

    runtime, port = default_runtime(), _free_port()
    kw = chat_template_kwargs(base, thinking)
    if runtime == "mlx":
        cmd = [*_uv([MLX_LM]), "mlx_lm.server", "--model", base, "--host", "127.0.0.1", "--port", str(port)]
        if kw:
            cmd += ["--chat-template-args", json.dumps(kw)]
    elif runtime == "vllm":
        cmd = serve_command(base, served_name=base, host="127.0.0.1", port=port)
        if "--default-chat-template-kwargs" in cmd and kw:
            cmd[cmd.index("--default-chat-template-kwargs") + 1] = json.dumps(kw)
    else:
        raise LocalError(f"an untrained model is served here with MLX (a Mac) or vLLM, not {runtime}: install vLLM, or "
                         f"load it in {runtime} yourself and score it there")
    logs = Path(state) / "serving"
    logs.mkdir(parents=True, exist_ok=True)
    log = logs / f"local-{base.replace('/', '--')}.log"
    proc = _spawn(cmd, log, tied=True)
    base_url = f"http://127.0.0.1:{port}/v1"
    try:
        _wait(base_url, base, proc, log, DOWNLOAD_SECONDS, cancelled, ask=runtime == "mlx")
    except BaseException:
        _end(proc)
        raise
    return {"base_url": base_url, "model": base, "runtime": runtime}, proc


def _start_for(state: Path, target: str, thinking: bool | None,
               cancelled: Callable[[], bool] | None) -> dict[str, Any] | None:
    """The server ``target`` needs on this machine, started; None when it answers without one."""
    from opentrain.evals.registry import Registry, RegistryError
    from opentrain.serve.serving import _running

    if target.startswith("local/"):
        rec, proc = _serve_base(state, target.removeprefix("local/"), thinking, cancelled)
    else:
        try:
            v = Registry(Path(state)).get(target)
        except RegistryError:
            return None  # the eval's own path says so
        s = v.serving or {}
        if v.backend != "local" or s.get("base_url") or (s.get("local") and _running(s["local"])):
            return None
        rec, proc = _launch(state, v.version, port=_free_port(), tied=True, cancelled=cancelled)

    def stop_it() -> None:
        if proc is not None:
            _end(proc)
        elif shutil.which("ollama"):
            subprocess.run(["ollama", "stop", rec["model"]], capture_output=True, timeout=60)

    return {**rec, "stop": stop_it}


@contextmanager
def scoring(state: Path, target: str, thinking: bool | None = None,
            cancelled: Callable[[], bool] | None = None) -> Iterator[None]:
    """While an eval asks ``target``, the server on this machine that answers it: started when nothing serves it yet
    and stopped after the last eval using it. ``target``: ``local/<hugging face id>``, a version trained here, or a
    prompt version on either. Anything else, and a server the person started, is left alone. An eval waits only for
    the server it needs itself, and a cancel ends the wait."""
    import re

    from opentrain.evals.registry import Registry, RegistryError

    for _ in range(3):  # a prompt version asks the model it wraps
        if not re.match(r"^(version:)?v\d+$", target):
            break
        target = target.removeprefix("version:")
        try:
            v = Registry(Path(state)).get(target)
        except RegistryError:
            break
        if not v.is_prompt:
            break
        target = v.checkpoint
    if not re.match(r"^(v\d+$|local/.)", target):
        yield
        return
    key = _base_key(target.removeprefix("local/"), thinking) if target.startswith("local/") else _version_key(state, target)
    with _changed:
        while key in _scoring and _scoring[key] is None:  # another eval is starting or stopping it
            if cancelled and cancelled():
                raise LocalError("cancelled")
            _changed.wait(0.5)
        up = _scoring.get(key)
        if up:
            up["users"] += 1
        else:
            _scoring[key] = None  # this eval's to start
    if not up:
        try:
            up = _start_for(state, target, thinking, cancelled)
        finally:
            _set(key, up and {**up, "users": 1})
    try:
        yield
    finally:
        if up:
            with _changed:
                rec = _scoring[key]
                rec["users"] -= 1
                last = rec["users"] <= 0
                if last:
                    _scoring[key] = None
                    _turns.pop(rec["base_url"], None)
            if last:
                try:
                    rec["stop"]()
                finally:
                    _set(key, None)


def _set(key: str, up: dict[str, Any] | None) -> None:
    """``key``'s server is up, or there is none any more; the evals waiting on it look again."""
    with _changed:
        _scoring.pop(key, None)
        if up:
            _scoring[key] = up
            if up.get("runtime") == "mlx":
                _turns[up["base_url"]] = threading.BoundedSemaphore(MLX_AT_ONCE)
        _changed.notify_all()
