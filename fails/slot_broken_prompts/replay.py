"""Offline replay documenting broken visible baselines in slot_trace check & loop."""

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / "working" / "slot_circuit"))
from panel import CODES, chains, pair_counts


def _decode(seq, codes):
    return [codes.index(x[0]) if x[0] in codes else -1 for x in seq]


def replay():
    loop = json.loads((ROOT / "loop.json").read_text(encoding="utf-8"))
    rows = chains()
    assert loop["rows"] == rows and loop["arm"] == "frozen"
    out = loop["out"]

    def forced_pairs(mode, sec_filter=None):
        ok = 0
        for i in range(0, 256, 2):
            if sec_filter is not None and rows[i]["second"] != sec_filter:
                continue
            r0, r1 = rows[i], rows[i + 1]
            _, a0, b0 = out[mode][i]
            _, a1, b1 = out[mode][i + 1]
            p0 = int(b0 > a0)
            p1 = int(b1 > a1)
            ok += int(p0 == r0["gold"] and p1 == r1["gold"])
        return ok

    native = {m: pair_counts(rows, _decode(out[m], CODES["chain"])) for m in ("visible", "direct", "repeat", "oracle", "soft", "hard")}
    top_toks = {m: Counter(x[0] for x in out[m]).most_common(3) for m in ("visible", "direct", "repeat", "oracle")}

    # Also check frozen-check visible failure from working/slot_circuit/results/frozen-check.json
    fc = json.loads((ROOT.parents[1] / "working" / "slot_circuit" / "results" / "frozen-check.json").read_text(encoding="utf-8"))
    fc_vis = pair_counts(fc["rows"], _decode(fc["out"]["visible"], CODES["check"]))

    return {
        "frozen_check_visible_pairs_of_64": fc_vis["both"],
        "loop_native_pairs_of_128": {m: native[m]["both"] for m in native},
        "loop_native_invalid_pairs": {m: native[m]["invalid"] for m in native},
        "loop_forced_pairs_visible": forced_pairs("visible"),
        "loop_forced_pairs_direct": forced_pairs("direct"),
        "loop_forced_pairs_repeat": forced_pairs("repeat"),
        "loop_oracle_sec0_AY_no_swap": forced_pairs("oracle", 0),
        "loop_oracle_sec1_AY_swapped": forced_pairs("oracle", 1),
        "top_predicted_tokens": top_toks,
    }


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2, sort_keys=True))
