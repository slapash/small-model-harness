"""Select by source metadata before inference; no raw transcript export."""

import json
import os
from collections import Counter
from pathlib import Path

from .mine import CUTS, agy, check, digest, hermes, split
from .world import reference

ROOT = Path.home() / ".cache/lfm3-replay/dec31"
SIZES = (36, 18, 18)
FAMILIES = (
    {"python", "pytest"},
    {"docs", "shell", "unittest"},
    {"web", "node", "data"},
)


def save(parts, root=ROOT):
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, rows in {
        **parts,
        "seals": {k: digest(v) for k, v in parts.items()},
    }.items():
        with (root / (name + ".json")).open("x") as f:
            os.fchmod(f.fileno(), 0o600)
            json.dump(rows, f)


def load(name, root=ROOT):
    seal = json.loads((root / "seals.json").read_text())[name]
    rows = json.loads((root / (name + ".json")).read_text())
    if digest(rows) != seal:
        raise ValueError("modified fixture")
    return rows


def describe(parts):
    for name, rows in parts.items():
        print(
            name,
            len(rows),
            len({r["session"] for r in rows}),
            "sessions",
            len({r["project"] for r in rows}),
            "projects",
            dict(Counter(r["source"] for r in rows)),
            sum(r["corrected"] for r in rows),
            "cue",
            dict(Counter(reference(r["case"]).split("(")[0] for r in rows)),
        )


if __name__ == "__main__":
    os.umask(0o077)
    pool = [*hermes(), *agy()]
    parts = split(pool, SIZES, FAMILIES, CUTS)
    describe(parts)
    check(parts, True)
    if tuple(len(parts[k]) for k in ("train", "dev", "test")) != SIZES:
        raise ValueError("insufficient data")
    save(parts)
    print("reloaded:", sum(len(load(k)) for k in parts), "of", len(pool), "receipts")
