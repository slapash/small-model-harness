"""Bounded, append-only local inference; only structural inputs cross the API."""

import argparse
import json
import os
import re
import resource
import time
from collections import Counter
from pathlib import Path
from statistics import median

from ..decision import SCHEMA, SUFFIX
from .freeze import ROOT, load
from .world import execute, request

RENAMES = {
    "read": "get",
    "done": "finish",
    "pass": "green",
    "fail": "red",
    "hold": "defer",
}
ARMS = (
    "stock",
    "decision-base",
    "decision-guarded",
    "decision-visible",
    "decision-internal",
    "decision-wrong",
    "decision-blank",
    "decision-native",
)


def translate(text, name, reverse=False):
    if name != "test":
        return text
    names = {v: k for k, v in RENAMES.items()} if reverse else RENAMES
    return re.sub(r"[a-z]+(?=\()", lambda m: names.get(m[0], "!"), text)


def message(c, name):
    text = (
        translate(SCHEMA, name) + SUFFIX + json.dumps(request(c), separators=(",", ":"))
    )
    return [{"role": "user", "content": text}]


def score(c, name, raw, eos):
    return execute(c, translate(raw, name, True) if eos else "")


def results(name, arm):
    return ROOT / f"{name}-{arm}.jsonl"


LATENT = {"decision-internal", "decision-wrong", "decision-native", "decision-blank"}


def eligible(rows, visible):
    if [r["id"] for r in rows] != [v["id"] for v in visible]:
        raise ValueError("incomplete or misaligned visible control")
    return [r for r, v in zip(rows, visible, strict=True) if v["grade"]["solved"]]


def measure(engine, name, arm, rows):
    if arm in LATENT:
        with results(name, "decision-visible").open() as src:
            visible = list(map(json.loads, src))
        subset = eligible(rows, visible)
        for r, v in zip(rows, visible, strict=True):
            assert (
                v["identity"] == engine.identity
                and v["trace"]["arm"] == "decision-visible"
            )
            assert v["grade"] == score(r["case"], name, v["raw"], v["trace"]["eos"])
        rows = subset
        if not rows:
            print(name, arm, "blocked by visible gate")
            return
    counts = Counter()
    times = []
    with results(name, arm).open("x") as out:
        for r in rows:
            c = r["case"]
            msg = message(c, name)
            start = time.monotonic()
            raw, trace = engine.generate(msg, [], arm, 24)
            elapsed = time.monotonic() - start
            grade = score(c, name, raw, trace["eos"])
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            record = {
                "id": r["id"],
                "raw": raw,
                "trace": trace,
                "grade": grade,
                "seconds": elapsed,
                "kib": rss,
                "identity": engine.identity,
            }
            print(json.dumps(record), file=out, flush=True)
            counts.update(grade)
            times.append(elapsed)
    print(
        name,
        arm,
        len(times),
        dict(counts),
        "median",
        round(median(times), 3),
        "RSS KiB",
        rss,
        flush=True,
    )


def main():
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=["train", "dev", "test"])
    ap.add_argument("arms", nargs="+", choices=ARMS)
    args = ap.parse_args()
    rows = load(args.split)
    from ..engine import REVISION, Engine

    e = Engine(Path.home() / ".cache/lfm3-audit" / REVISION)
    for arm in args.arms:
        measure(e, args.split, arm, rows)


if __name__ == "__main__":
    main()
