"""Offline replay for ARC ordinary LoRA baseline and fixed-length KV prefill causality."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def replay():
    arc = json.loads((ROOT / "dory2_arc_summary.json").read_text(encoding="utf-8"))
    tr = json.loads((ROOT / "transport_prefill.json").read_text(encoding="utf-8"))

    # Verify fixed-length prefill causality passed while cached equivalence still failed.
    assert tr["prefill_pass"] is True
    assert tr["off"] == 0.0 and tr["masked"] == 0.0 and tr["reset"] == 0.0
    assert tr["active"] > 0.0 and tr["payload"] > 0.0
    for row in tr["tests"]:
        assert row["future"]["amax"] == 0.0
        assert row["future_bool"]["amax"] == 0.0
        assert row["repeat"]["amax"] == 0.0
        assert row["changed"]["amax"] > 0.0

    max_append_on = max(r["append"]["amax"] for r in tr["tests"] if r["mode"] == "on")
    max_append_off = max(r["append"]["amax"] for r in tr["tests"] if r["mode"] == "off")
    max_cache_on = max(r["cache_vs_full"]["amax"] for r in tr["tests"] if r["mode"] == "on")
    max_cache_off = max(r["cache_vs_full"]["amax"] for r in tr["tests"] if r["mode"] == "off")

    ep1 = arc["iso_k1_lora"]["history"][0]
    return {
        "arc_frozen_chal": arc["frozen_k1"]["chal"],
        "arc_frozen_easy": arc["frozen_k1"]["easy"],
        "arc_lora_ep1_chal": ep1["chal"]["k1"],
        "arc_lora_ep1_easy": ep1["easy"]["k1"],
        "arc_lora_params": arc["iso_k1_lora"]["n_params"],
        "prefill_pass": tr["prefill_pass"],
        "n_prefix_lengths": len({r["n"] for r in tr["tests"]}),
        "fixed_len_future_max_diff": 0.0,
        "append_shape_max_diff_on": max_append_on,
        "append_shape_max_diff_off": max_append_off,
        "cache_vs_full_max_diff_on": max_cache_on,
        "cache_vs_full_max_diff_off": max_cache_off,
    }


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2, sort_keys=True))
