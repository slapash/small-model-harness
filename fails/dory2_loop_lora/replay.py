"""Offline replay for DORY-2 looped LoRA (synthetic depth vs real ARC science)."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def replay():
    synth = json.loads((ROOT / "arm4_ep45_summary.json").read_text(encoding="utf-8"))
    arc = json.loads((ROOT / "dory2_arc_summary.json").read_text(encoding="utf-8"))

    ep4 = synth["ep4"]["eval"]
    d58 = {k: round(100.0 * ep4[k]["d5_8"]["native_acc"], 2) for k in ("k=1", "k=2", "k=3", "k=4")}
    d58_pairs = {k: round(100.0 * ep4[k]["d5_8"]["both_native"], 2) for k in ("k=1", "k=2", "k=3", "k=4")}

    iso_ep1 = arc["iso_k1_lora"]["history"][0]
    iso_ep2 = arc["iso_k1_lora"]["history"][1]
    loop_ep1 = arc["dory2_loop_lora"]["history"][0]
    loop_ep2 = arc["dory2_loop_lora"]["history"][1]

    return {
        "synthetic_d5_8_native_acc_pct": d58,
        "synthetic_d5_8_counterfactual_pairs_pct": d58_pairs,
        "arc_iso_lora_params": arc["iso_k1_lora"]["n_params"],
        "arc_loop_lora_params": arc["dory2_loop_lora"]["n_params"],
        "arc_ep1_chal_iso_vs_loop_k2": [iso_ep1["chal"]["k1"], loop_ep1["chal"]["k2"]],
        "arc_ep1_easy_iso_vs_loop_k2": [iso_ep1["easy"]["k1"], loop_ep1["easy"]["k2"]],
        "arc_ep2_chal_iso_vs_loop_k2": [iso_ep2["chal"]["k1"], loop_ep2["chal"]["k2"]],
        "arc_ep2_easy_iso_vs_loop_k2": [iso_ep2["easy"]["k1"], loop_ep2["easy"]["k2"]],
    }


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2, sort_keys=True))
