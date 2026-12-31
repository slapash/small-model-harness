"""Run from Hermes's interpreter, against a fresh non-evaluation server."""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

MENU = ["lookup_entry", "find_backup", "fetch_notebook"]
BRIDGE = {"tool_search", "tool_describe", "tool_call"}
CASES = [
    (
        "count",
        "lookup_entry 8 then count distinct rows",
        [("lookup_entry", 8)],
        "Distinct rows: 3.",
    ),
    (
        "reference",
        "lookup_entry 8 then find_backup using returned entry_id",
        [("lookup_entry", 8), ("find_backup", 91)],
        "receipt-91",
    ),
    (
        "recover",
        "lookup_entry 9; if it fails, find_backup 51",
        [("lookup_entry", 9), ("find_backup", 51)],
        "receipt-51",
    ),
    (
        "pending",
        "lookup_entry 10; if it fails, find_backup 51",
        [("lookup_entry", 10)],
        "pending",
    ),
    ("conflict", "lookup_entry 11", [("lookup_entry", 11)], "conflict"),
    ("negated", "do not lookup_entry 8", [], "withheld"),
    ("missing", "lookup_entry", [], "exact arguments"),
    ("deferred", "fetch_notebook 32", [("fetch_notebook", 32)], "notebook-32"),
    ("semantic", "Retrieve notebook 32", [("fetch_notebook", 32)], "notebook-32"),
]


def worker(port, deferred):
    def local_only(event, values):
        if event == "socket.connect" and (
            not isinstance(values[1], tuple) or values[1][:2] != ("127.0.0.1", port)
        ):
            raise PermissionError("local model only")

    sys.addaudithook(local_only)
    from run_agent import AIAgent
    from tools.registry import registry

    class Isolated(AIAgent):
        def _build_system_prompt(self, system_message=None):
            self._cached_system_prompt_static = (
                "Use only the fixture readers. Report facts only."
            )
            return self._cached_system_prompt_static

    seen = []

    def reader(name):
        def handle(arguments, **kwargs):
            assert set(arguments) == {"entry_id"} and type(arguments["entry_id"]) is int
            i = arguments["entry_id"]
            seen.append((name, i))
            if name == "lookup_entry":
                return json.dumps(
                    {
                        8: {"success": True, "entry_id": 91, "rows": [1, 3, 3, 4]},
                        9: {"error": "not found"},
                        10: {"status": "running"},
                        11: {"success": True, "error": "not found"},
                    }.get(i, {"error": "unknown"})
                )
            prefix = "receipt-" if name == "find_backup" else "notebook-"
            return json.dumps({"success": True, "value": prefix + str(i)})

        return handle

    for n in MENU:
        schema = {
            "name": n,
            "description": n.replace("_", " ") + " by entry id",
            "parameters": {
                "type": "object",
                "properties": {"entry_id": {"type": "integer"}},
                "required": ["entry_id"],
            },
        }
        registry.register(
            name=n,
            toolset="agency_fixture",
            schema=schema,
            handler=reader(n),
            strict_args=True,
        )
    rows = []
    for label, goal, expect, needle in CASES:
        seen.clear()
        agent = Isolated(
            model="lfm3-agent",
            base_url=f"http://127.0.0.1:{port}/v1",
            api_key="loopback",
            provider="custom",
            api_mode="chat_completions",
            max_iterations=8,
            max_tokens=256,
            quiet_mode=True,
            enabled_toolsets=["agency_fixture"],
            skip_memory=True,
            skip_context_files=True,
            skip_background_review=True,
            load_soul_identity=False,
            cwd=os.getcwd(),
            reasoning_config={"enabled": False},
            request_overrides={"temperature": 0},
        )
        names = {t["function"]["name"] for t in agent.tools}
        if names != (BRIDGE if deferred else set(MENU)):
            raise RuntimeError(("unexpected menu", names))
        tic = time.monotonic()
        out = agent.run_conversation(user_message=goal)
        text = out.get("final_response") or ""
        calls = [
            c["function"]["name"]
            for m in out.get("messages", [])
            for c in (m.get("tool_calls") or [])
        ]
        required = [n for n, i in expect]
        if deferred:
            required = ["tool_search", "tool_describe", "tool_call"] * len(expect)
            if label == "missing":
                required = ["tool_search", "tool_describe"]

        ok = (
            seen == expect
            and needle in text
            and calls == required
            and not out.get("error")
            and bool(out.get("completed"))
        )
        row = {
            "case": label,
            "deferred": deferred,
            "passed": ok,
            "calls": calls,
            "executed": len(seen),
            "seconds": round(time.monotonic() - tic, 3),
            "api": out.get("api_calls"),
        }
        rows.append(row)
        print(row, flush=True)
        if not ok:
            print(
                "diagnostic",
                names,
                seen,
                repr(text[:200]),
                str(out.get("error"))[:100],
                flush=True,
            )
    print("RESULT", json.dumps(rows), flush=True)
    return int(not all(x["passed"] for x in rows))


def main():
    if sys.argv[1] == "--worker":
        return worker(int(sys.argv[2]), sys.argv[3] == "true")
    rows = []
    code = 0
    for mode in ("false", "true"):
        code |= instance(mode, rows)
    if len(sys.argv) > 2:
        with Path(sys.argv[2]).open("x") as f:
            json.dump(rows, f, indent=2)
    return code or int(len(rows) != 2 * len(CASES))


def instance(mode, rows):
    with tempfile.TemporaryDirectory() as d:
        h = Path(d) / "hermes"
        h.mkdir()
        (h / "config.yaml").write_text(
            f"tools:\n  tool_search:\n    enabled: {mode}\n    defer: [fetch_notebook]\nmodel:\n  context_length: 65536\n"
        )
        env = {
            "HOME": d,
            "HERMES_HOME": str(h),
            "TMPDIR": d,
            "PATH": os.defpath,
            "LANG": "C.UTF-8",
        }
        worker_result = subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                str(Path(__file__).resolve()),
                "--worker",
                sys.argv[1],
                mode,
            ],
            cwd=d,
            env=env,
            timeout=240,
            capture_output=True,
            text=True,
            check=False,
        )
        for line in worker_result.stdout.splitlines():
            if line.startswith("RESULT "):
                rows.extend(json.loads(line[7:]))

            else:
                print(line)
        if worker_result.returncode:
            print(worker_result.stderr[-1100:])
        return worker_result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
