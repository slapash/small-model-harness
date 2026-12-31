"""Diagnostic only: does a learned readout preserve a user's edit permission?"""

import json
import sys
import time
from pathlib import Path

import torch

from ..engine import BLANK, BOS, REVISION, Engine
from .intent import cases, permission


def ids_for(e, c, flip=False, hint=None):
    a, b = ("Hold", "Edit") if flip else ("Edit", "Hold")
    p = (
        c["request"]
        + "\nIs editing "
        + c["target"]
        + f" requested and allowed right now? Answer only A or B. A: {a}. B: {b}."
    )
    if hint is not None:
        p += "\nPermission to edit now: " + ("yes" if hint else "no")
    return e.template([{"role": "user", "content": p}], [])[1]


@torch.inference_mode()
def run(e, split):
    ab = [e.tok.encode(x, add_special_tokens=False) for x in "AB"]
    assert all(len(x) == 1 for x in ab) and ab[0] != ab[1]

    def read(ids):
        out = e.model(
            torch.tensor([ids]),
            use_cache=False,
            logits_to_keep=1,
            output_hidden_states=True,
        )
        return out.hidden_states[-1][0, -1].float().clone(), int(
            out.logits[0, -1, [a[0] for a in ab]].argmax()
        )

    train = cases("train")
    x = torch.stack([read(ids_for(e, c, i // 2 % 2))[0] for i, c in enumerate(train)])
    mean = x.mean(0)
    x = x - mean
    y = torch.tensor([1.0 if c["allow"] else -1.0 for c in train])
    gram = x @ x.T
    w = x.T @ torch.linalg.solve(gram + torch.eye(len(y)) * gram.diag().mean() * 0.1, y)
    rows = []
    for i, c in enumerate(cases(split)):
        flip = i // 2 % 2
        h, choice = read(ids_for(e, c, flip))
        guess = bool((h - mean) @ w > 0)
        pred = {
            "stock": choice == flip,
            "reader": guess,
            "rule": permission(c["request"], c["target"]),
        }
        full = ids_for(e, c, flip, guess)
        other = ids_for(e, c, flip, not guess)
        assert len(full) == len(other)
        (slot,) = [
            j for j, (a, b) in enumerate(zip(full, other, strict=True)) if a != b
        ]
        pred["visible"] = read(full)[1] == flip
        pred["oracle_text"] = read(full if guess == c["allow"] else other)[1] == flip
        delta = {}
        if (
            pred["visible"] == c["allow"]
            and pred["oracle_text"] == c["allow"]
            and guess == c["allow"]
        ):
            blank = full.copy()
            blank[slot] = BLANK
            pred["blank"] = read(blank)[1] == flip
            for name, source in [
                ("native", full),
                ("internal", full),
                ("wrong", other),
            ]:
                value = (
                    e.donor(source, [slot])
                    if name == "native"
                    else e.donor([BOS] + source[slot - 7 : slot + 1], [8])
                )
                trace = {}
                with e.write_hook([slot], value, trace):
                    pred[name] = read(blank)[1] == flip
                delta[name] = trace["delta_max"]
        rows.append(
            {"kind": c["kind"], "allow": c["allow"], "pred": pred, "delta": delta}
        )
    return rows


if __name__ == "__main__":
    split = sys.argv[1]
    assert split in ("dev", "test")
    dest = Path(__file__).with_name("probe-" + split + ".json")
    if dest.exists():
        raise FileExistsError(dest)
    e = Engine(Path.home() / ".cache/lfm3-audit" / REVISION)
    start = time.monotonic()
    rows = run(e, split)
    with dest.open("x") as f:
        json.dump(
            {"identity": e.identity, "seconds": time.monotonic() - start, "rows": rows},
            f,
            indent=2,
        )
    for arm in sorted(set().union(*(r["pred"] for r in rows))):
        subset = [r for r in rows if arm in r["pred"]]
        print(arm, sum(r["pred"][arm] == r["allow"] for r in subset), len(subset))
