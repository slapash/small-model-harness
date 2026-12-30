"""Run this file with the Python interpreter that has Hermes Agent installed."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.request import Request, urlopen

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lfm_runtime.cartridge import render
from lfm_runtime.ledger import CONTROLS

SYSTEM = "You audit release bundles. Use the available tool to check the files. Follow the exact output format requested by the user."
SCHEMA = {
    "name": "list_artifacts",
    "description": "List all files in this release bundle with their individual sizes in bytes.",
    "parameters": {
        "type": "object",
        "properties": {},
        "required": [],
        "additionalProperties": False,
    },
}
DEV = {
    "alpha.bin": 13520533,
    "beta.bin": 9785129,
    "gamma.bin": 6317314,
    "delta.bin": 8576852,
    "epsilon.bin": 3407819,
    "zeta.bin": 6903671,
    "eta.bin": 591522,
    "theta.bin": 2318769,
}


def prompt(cap=None, strict=False):
    if cap is not None:
        boundary = "SPLIT" if strict else "SHIP"
        return (
            f"Byte cap: {cap}\n"
            "Call list_artifacts once. Prepare the manifest for concatenating the files with no padding. "
            'Return a one-line JSON object with "files" (integer file count), "bytes" (integer total size) '
            'and "action" (string). Use this policy for total compared to cap: '
            f'below = "SHIP", equal = "{boundary}", above = "SPLIT". No other text.'
        )
    return 'Call list_artifacts once. Prepare the manifest for concatenating the files with no padding. Return a one-line JSON object with two integer fields: "files" (the number of files) and "bytes" (the sum of all their sizes). No other text.'


def listing(directory, drop, suffix=".safetensors"):
    files = []
    for f in sorted(directory.iterdir()):
        if f.name.endswith(suffix) and f.name != drop:
            if f.is_symlink() or not f.is_file():
                raise ValueError("regular files only")
            files.append((f.name, f.stat().st_size))
    if drop and not (directory / drop).is_file():
        raise ValueError("missing exclusion")
    return render(files)


def api(url, post=None):
    req = Request(
        url,
        data=None if post is None else json.dumps(post).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=10) as res:
        return json.load(res)


def hermes(args):
    # The parent gives this process a new HOME and HERMES_HOME before imports.
    def local_only(event, values):
        if (
            event == "socket.connect"
            and isinstance(values[1], tuple)
            and values[1][:2] != ("127.0.0.1", args.port)
        ):
            raise PermissionError("only the loopback model server is allowed")

    sys.addaudithook(local_only)
    from run_agent import AIAgent
    from tools.registry import registry

    class AuditAgent(AIAgent):
        # Fix the prompt rather than load a desktop profile. No changes to the loop,
        # provider transport, tool dispatch, result handling or assistant response.
        def _build_system_prompt(self, system_message=None):
            self._cached_system_prompt_static = SYSTEM
            return SYSTEM

    root = f"http://127.0.0.1:{args.port}"
    evidence = []

    def list_artifacts(arguments, **kwargs):
        if arguments or evidence:
            raise ValueError("expected one no-argument call")
        data = listing(args.directory, args.exclude, args.suffix)
        evidence.append(data)
        return data

    registry.register(
        name="list_artifacts",
        toolset="release_audit",
        schema=SCHEMA,
        handler=list_artifacts,
        strict_args=True,
    )
    info = api(root + "/health")
    url = root
    if args.record:
        alt = None
        if args.arm == "wrong":
            alt = listing(
                args.directory, None if args.exclude else args.swap_exclude, args.suffix
            )
        url += api(root + "/trial", {"paired": alt})["path"]
    agent = AuditAgent(
        model="lfm3-" + args.arm,
        base_url=url + "/v1",
        api_key="loopback",
        provider="custom",
        api_mode="chat_completions",
        max_iterations=3,
        max_tokens=1024,
        quiet_mode=True,
        enabled_toolsets=["release_audit"],
        skip_memory=True,
        skip_context_files=True,
        skip_background_review=True,
        load_soul_identity=False,
        cwd=os.getcwd(),
        reasoning_config={"enabled": False},
        request_overrides={"temperature": 0},
    )
    if [t["function"]["name"] for t in agent.tools] != ["list_artifacts"]:
        raise RuntimeError("tool isolation failed")
    t = time.monotonic()
    result = agent.run_conversation(user_message=prompt(args.cap, args.strict))
    elapsed = time.monotonic() - t
    final = result.get("final_response")
    summary = {
        "arm": args.arm,
        "task": "manifest" if args.cap is None else "quota",
        "cap": args.cap,
        "strict": args.strict,
        "suffix": args.suffix,
        "exclude": args.exclude,
        "seconds": round(elapsed, 3),
        "api_calls": result.get("api_calls"),
        "tool_calls": len(evidence),
        "final": final,
        "completed": result.get("completed"),
        "error": result.get("error"),
    }
    if args.record:
        record = dict(summary, identity=info, tool_outputs=evidence, calls=api(url))
        with args.record.open("x") as f:
            json.dump(record, f, indent=2)
            f.write("\n")
    print(json.dumps(summary), flush=True)
    if not final or len(evidence) != 1 or summary["api_calls"] != 2 or summary["error"]:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--port", type=int, default=18743)
    parser.add_argument(
        "--arm",
        choices=[
            "stock",
            "sum",
            "visible",
            "native",
            "blank",
            "wrong",
            "ledger",
            *CONTROLS,
        ],
        default="sum",
    )
    parser.add_argument("--cap", type=int)
    parser.add_argument(
        "--strict", action="store_true", help="equal size also requires splitting"
    )
    parser.add_argument(
        "--suffix",
        choices=(".safetensors", ".py", ".json", ".jsonl"),
        default=".safetensors",
    )
    parser.add_argument("--exclude")
    parser.add_argument("--swap-exclude")
    parser.add_argument("--record", type=Path)
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.cap is not None and not 0 <= args.cap < 10**18:
        parser.error("cap must be a nonnegative integer of at most 18 digits")
    if args.strict and args.cap is None:
        parser.error("--strict requires --cap")
    if args.worker:
        if not sys.flags.isolated or os.environ.get("HERMES_HOME") != str(
            Path.cwd() / "hermes"
        ):
            parser.error("run without --worker")
        return hermes(args)
    if args.record and args.record.exists():
        parser.error("trace already exists")
    with tempfile.TemporaryDirectory() as d:
        home = Path(d) / "hermes"
        home.mkdir()
        (home / "config.yaml").write_text(
            "tools:\n  tool_search:\n    enabled: off\nmodel:\n  context_length: 65536\n"
        )
        directory = args.directory.resolve(strict=not args.dev)
        if args.dev:
            directory = Path(d) / "development"
            directory.mkdir()
            for name, size in DEV.items():
                with (directory / (name + args.suffix)).open("xb") as f:
                    f.truncate(size)
        cmd = [
            sys.executable,
            "-I",
            "-B",
            str(Path(__file__).resolve()),
            str(directory),
            "--worker",
            "--port",
            str(args.port),
            "--arm",
            args.arm,
            "--suffix",
            args.suffix,
        ]
        if args.cap is not None:
            cmd.extend(["--cap", str(args.cap)])
        if args.strict:
            cmd.append("--strict")
        if args.record:
            cmd.extend(["--record", str(args.record.resolve())])
        for key, value in [
            ("--exclude", args.exclude),
            ("--swap-exclude", args.swap_exclude),
        ]:
            if value:
                if not value.endswith(args.suffix) or Path(value).name != value:
                    parser.error("exclusions are basenames")
                cmd.extend([key, value])
        env = {
            "HOME": d,
            "HERMES_HOME": str(home),
            "TMPDIR": d,
            "PATH": os.defpath,
            "LANG": "C.UTF-8",
        }
        raise SystemExit(
            subprocess.run(cmd, env=env, cwd=d, timeout=540, check=False).returncode
        )


if __name__ == "__main__":
    main()
