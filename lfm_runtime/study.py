"""Bounded local Hermes evaluations. Archive once; no model work on import."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .audit import DEV, listing
from .cartridge import render
from .replay import HERE, check, check_repeat, check_trace, parse

DATA = HERE / "evidence" / "ledger"
VISIBLE = "ledger-visible"
ARMS = (
    VISIBLE,
    "ledger",
    "ledger-wrong",
    "ledger-native",
    "ledger-blank",
    "sum",
    "stock",
)


def specs():
    transfer = json.loads((HERE / "transfer.json").read_text())
    dev = {k + ".safetensors": v for k, v in DEV.items()}
    subset = {k: v for k, v in dev.items() if k != "alpha.bin.safetensors"}
    cases = {"r4-" + k: {"files": transfer[k], "external": k} for k in ("post", "tail")}
    cases.update(
        {
            "r5-under": {
                "files": subset,
                "dev": True,
                "drop": "alpha.bin.safetensors",
                "cap": 40000000,
            },
            "r5-over": {"files": dev, "dev": True, "cap": 40000000},
            "r5-equal": {"files": dev, "dev": True, "cap": sum(dev.values())},
            "r5-strict": {
                "files": dev,
                "dev": True,
                "cap": sum(dev.values()),
                "strict": True,
            },
        }
    )
    frozen = HERE / "held_ledger.json"
    if frozen.exists():
        cases.update(json.loads(frozen.read_text()))
    return cases


def truth(case):
    sizes = case["files"]
    total = sum(sizes.values())
    result = {"files": len(sizes), "bytes": total}
    if "cap" in case:
        fits = total < case["cap"] if case.get("strict") else total <= case["cap"]
        result["action"] = "SHIP" if fits else "SPLIT"
    return result


def path(name, arm, base=DATA):
    return base / f"{name}-{arm}.json"


def assess(r, arm, case):
    cap, strict = case.get("cap"), case.get("strict", False)
    assert r["cap"] == cap and r["strict"] is strict
    assert r["suffix"] == case.get("suffix", ".safetensors") and r[
        "exclude"
    ] == case.get("drop")
    raw = r["calls"][1]["raw"].strip()
    if r["calls"][1]["finish"] == "tool_calls":
        check_repeat(r, arm, case["files"], cap, strict)
        return None
    if raw == r["final"]:
        return check(r, arm, case["files"], cap, strict)
    # Hermes can omit the closing tag. Fail the artifact, never recover a JSON suffix.
    assert raw.count("</think>") == 1 and raw.replace("</think>", "") == r["final"]
    assert check_trace(r, arm, case["files"], cap, strict) is None
    assert parse(r["final"], cap is not None) is None
    return None


def run(name, case, arm, root, out):
    suffix = case.get("suffix", ".safetensors")
    if "external" in case:
        if not root:
            raise ValueError("--artifacts is required for R4")
        directory = root / case["external"]
    else:
        directory = HERE.parent / case.get("directory", ".")
    flags = ["--suffix", suffix]
    if case.get("dev"):
        flags.append("--dev")
    elif listing(directory, None, suffix) != render(sorted(case["files"].items())):
        raise ValueError("filesystem inventory drift")
    if "drop" in case:
        flags.extend(["--exclude", case["drop"]])
    if "cap" in case:
        flags.extend(["--cap", str(case["cap"])])
    if case.get("strict"):
        flags.append("--strict")
    record = path(name, arm, out)
    if not record.exists():
        proc = subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                str(HERE / "audit.py"),
                str(directory),
                "--arm",
                arm,
                "--record",
                str(record),
                *flags,
            ],
            timeout=125,
            check=False,
            stdout=subprocess.DEVNULL,
        )
        if proc.returncode:
            if proc.returncode != 1 or not record.exists():
                proc.check_returncode()
            failed = json.loads(record.read_text())
            check_repeat(
                failed, arm, case["files"], case.get("cap"), case.get("strict", False)
            )
    r = json.loads(record.read_text())
    answer = assess(r, arm, case)
    print(name, arm, r["seconds"], r["final"][:160], flush=True)
    return answer


def main():
    parser = argparse.ArgumentParser()
    cases = specs()
    parser.add_argument("names", choices=list(cases), nargs="+")
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--out", type=Path, default=DATA)
    parser.add_argument("--visible-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    live = []
    for name in args.names:
        case = cases[name]
        if run(name, case, VISIBLE, args.artifacts, args.out) == truth(case):
            live.append(name)
        else:
            print(name, "STOP: literal control failed", flush=True)
    if not args.visible_only:
        for arm in ARMS[1:]:
            for name in live:
                run(name, cases[name], arm, args.artifacts, args.out)


if __name__ == "__main__":
    main()
