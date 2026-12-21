"""``opentrain model``: serve the live version (OpenAI-compatible), list or switch versions, export or run a version
on this machine, connect a coding agent."""

from __future__ import annotations

import argparse
import json
import os
import sys

from opentrain.kernel.state import ensure


def _state(p) -> None:
    p.add_argument("--state", default=None, help="the project folder, or a state folder (default: this project)")


def _table(rows: list[list[str]], header: list[str]) -> str:
    widths = [max(len(str(r[i])) for r in [header, *rows]) for i in range(len(header))]
    fmt = lambda r: "  ".join(str(c).ljust(w) for c, w in zip(r, widths)).rstrip()  # noqa: E731
    return "\n".join([fmt(header), fmt(["-" * w for w in widths]), *(fmt(r) for r in rows)])


def cmd_serve(args) -> int:
    from opentrain.serve.serving import Handoff, live_version, make_server

    d = ensure(args.state)
    handoff = None
    if args.handoff:
        if not args.handoff_model:
            print("--handoff needs --handoff-model (the frontier model name at that endpoint)", file=sys.stderr)
            return 2
        handoff = Handoff(args.handoff, args.handoff_model, args.handoff_key_env)
    try:
        server = make_server(d, args.host, args.port, handoff,
                             password=args.password or os.environ.get("OPENTRAIN_MODEL_SERVE_PASSWORD"))
    except ValueError as exc:
        print(f"opentrain model serve: {exc}", file=sys.stderr)
        return 2
    host, port = server.server_address[:2]
    print(f"Serving   http://{host}:{port}/v1  (opentrain/current -> {live_version(d) or 'nothing live yet'})")
    if handoff:
        print(f"Handoff   {handoff.model} at {handoff.base_url} when the specialist fails")
    print(f"Log       {d / 'serving' / 'requests.jsonl'}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def cmd_model_ls(args) -> int:
    from opentrain.evals.registry import Registry
    from opentrain.serve.serving import live_version

    d = ensure(args.state)
    reg = Registry(d)
    versions = reg.versions()
    if args.json:
        print(json.dumps([v.__dict__ for v in versions], indent=2, default=str))
        return 0
    if not versions:
        print("No model versions yet.")
        return 0
    live = live_version(d)
    cur = reg.current()
    rows = []
    for v in versions:
        mark = ("live " if v.version == live else "") + ("current" if cur and v.version == cur.version else "")
        rows.append([v.version, v.backend, v.base_model, v.decision, mark.strip(), v.checkpoint])
    print(_table(rows, ["Version", "Backend", "Base", "Decision", "", "Checkpoint"]))
    return 0


def cmd_model_use(args) -> int:
    from opentrain.evals.registry import Registry, RegistryError
    from opentrain.recipes.backends.fake import SIMULATED
    from opentrain.serve.serving import ServingError, endpoint_for, project_gpu, start_local_server, use_version

    d = ensure(args.state)
    try:
        v = Registry(d).get(args.version)
        if v.checkpoint.startswith("fake://"):
            print(f"warning: {v.version} is {SIMULATED}", file=sys.stderr)
        elif v.backend == "local" and not (v.serving or {}).get("base_url"):
            ep, pid = start_local_server(v, d)
            print(f"Started   local server pid {pid} at {ep.base_url} (model {ep.model}); log in "
                  f"{d / 'serving'}")
        else:
            endpoint_for(v, project_gpu(d, v.base_model))
        use_version(d, v.version, why=args.why)
    except (RegistryError, ServingError) as e:
        print(e, file=sys.stderr)
        return 1
    print(f"opentrain/current -> {v.version}. A running `opentrain serve` picks this up on the next request.")
    return 0


def cmd_export(args) -> int:
    from opentrain.serve import local

    d = ensure(args.state)
    try:
        res = local.export(d, args.version, args.as_, quant=args.quant, out=args.out)
    except local.LocalError as exc:
        print(f"opentrain model export: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(res, indent=2))
        return 0
    print(f"{res['version']} as {res['format']}: {res['path']} ({res['bytes'] / 1e9:.2f} GB, base {res['base_model']})")
    if args.as_ == "gguf":
        print(f"Ollama:    printf 'FROM {res['path']}\\n' > Modelfile && ollama create opentrain-{res['version']} -f Modelfile")
        print("LM Studio: lms import " + res["path"])
    elif args.as_ == "mlx":
        print(f"Serve:     mlx_lm.server --model {res['path']}")
    return 0


def cmd_run(args) -> int:
    from opentrain.serve import local

    d = ensure(args.state)
    try:
        rec = local.run(d, args.version, args.runtime, port=args.port, quant=args.quant, name=args.name)
    except local.LocalError as exc:
        print(f"opentrain model run: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(rec, indent=2))
        return 0
    print(f"Running   {args.version} with {rec['runtime']} at {rec['base_url']} (model {rec['model']!r})")
    if rec.get("pid"):
        print(f"Stop      opentrain model stop {args.version}   (or opentrain gpus --stop)")
    print(f"Try       curl {rec['base_url']}/chat/completions -H 'content-type: application/json' "
          f"-d '{{\"model\": \"{rec['model']}\", \"messages\": [{{\"role\": \"user\", \"content\": \"hi\"}}]}}'")
    return 0


def cmd_stop(args) -> int:
    from opentrain.serve import local

    d = ensure(args.state)
    try:
        stopped = local.stop(d, args.version)
    except local.LocalError as exc:
        print(f"opentrain model stop: {exc}", file=sys.stderr)
        return 1
    print(f"Stopped {args.version}'s local server" if stopped else f"{args.version} had no local server running")
    return 0


def cmd_connect(args) -> int:
    from opentrain.serve.serving import client_config

    print(client_config(args.client, host=args.host, port=args.port))
    return 0


def parser() -> argparse.ArgumentParser:
    from opentrain.serve.serving import DEFAULT_PORT

    top = argparse.ArgumentParser(prog="opentrain model")
    sub = top.add_subparsers(dest="what", required=True)
    p = sub.add_parser("serve", help="OpenAI-compatible endpoint for opentrain/current, hot-switchable")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--handoff", metavar="URL", help="frontier OpenAI-compatible base URL to use when the specialist fails")
    p.add_argument("--handoff-model", help="model name at the handoff endpoint")
    p.add_argument("--handoff-key-env", help="environment variable that holds the handoff endpoint's key")
    p.add_argument("--password", help="needed with a --host beyond this machine: clients send it as their API key "
                   "(or OPENTRAIN_MODEL_SERVE_PASSWORD)")
    _state(p)
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("ls", help="list versions")
    p.add_argument("--json", action="store_true", help="print machine-readable output")
    _state(p)
    p.set_defaults(fn=cmd_model_ls)
    p = sub.add_parser("use", help="point opentrain/current at a version (no restart needed)")
    p.add_argument("version")
    p.add_argument("--why", default="manual", help="recorded with the switch")
    _state(p)
    p.set_defaults(fn=cmd_model_use)

    from opentrain.serve.local import FORMATS, PORT, RUNTIMES

    p = sub.add_parser("export", help="a version's weights for other tools: adapter, merged, mlx or gguf")
    p.add_argument("version")
    p.add_argument("--as", dest="as_", choices=FORMATS, default="gguf")
    p.add_argument("--quant", help="gguf: q8_0 (default), bf16 or f16; mlx: 4 or 8 bits")
    p.add_argument("--out", help="copy the result into this folder (default: it stays in .opentrain/models/local/)")
    p.add_argument("--json", action="store_true", help="print machine-readable output")
    _state(p)
    p.set_defaults(fn=cmd_export)

    p = sub.add_parser("run", help="run a version on this machine as an OpenAI-compatible server")
    p.add_argument("version")
    p.add_argument("--runtime", choices=RUNTIMES, help="default: mlx on Apple silicon, else vllm, ollama or llama.cpp")
    p.add_argument("--port", type=int, default=PORT)
    p.add_argument("--quant", help="mlx: 4 or 8 bits; gguf runtimes: q8_0 (default), bf16, or for Ollama q4_K_M")
    p.add_argument("--name", help="the model name it answers to (default opentrain-<version>)")
    p.add_argument("--json", action="store_true", help="print machine-readable output")
    _state(p)
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("stop", help="stop a version's local server")
    p.add_argument("version")
    _state(p)
    p.set_defaults(fn=cmd_stop)

    p = sub.add_parser("connect", help="print config for a coding agent to use opentrain serve")
    p.add_argument("client", choices=["pi", "opencode", "claude"])
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    _state(p)
    p.set_defaults(fn=cmd_connect)
    return top


def main(argv: list[str]) -> int:
    a = parser().parse_args(argv)
    return a.fn(a)
