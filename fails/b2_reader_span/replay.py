"""Offline replay for the reworked B2 span reader (v2) regression in reachability pairs."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def replay():
    data = json.loads((ROOT / "summary_v2.json").read_text(encoding="utf-8"))
    old = data["old_frozen_tap15_last_name"]
    best = data["rework_v2"]["policy_sys_L14"]["fresh"]
    shuf = data["rework_v2"]["policy_sys_L14"]["shuffled"]
    return {
        "old_exact_actions": old["exact_actions"],
        "old_reach_pairs": old["reach_pairs"],
        "old_spurious_total": old["spurious_total"],
        "rework_best_arm": "policy_sys_L14",
        "rework_exact_actions": best["exact_actions"],
        "rework_registry_triples": best["registry_triples"],
        "rework_reach_pairs": best["reach_pairs"],
        "rework_spurious_total": best["spurious_total"],
        "rework_shuffled_exact_actions": shuf["exact_actions"],
    }


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2, sort_keys=True))
