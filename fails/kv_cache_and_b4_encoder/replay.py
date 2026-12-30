"""Offline replay for B2 live writer preflight failures and B4 rank-16 encoder vs text."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def replay():
    pf = json.loads((ROOT / "b2_writer_preflight_gpu.json").read_text(encoding="utf-8"))
    failed_checks = [c["name"] for c in pf["checks"] if not c["ok"]]
    passed_checks = [c["name"] for c in pf["checks"] if c["ok"]]

    # Cross-check with fixed-length prefill transport audit and B4 receipts summary
    tr = json.loads((ROOT.parents[1] / "working" / "arc_lora" / "transport_prefill.json").read_text(encoding="utf-8"))
    b4 = json.loads((ROOT.parents[1] / "history" / "receipt-summary.json").read_text(encoding="utf-8"))

    max_cache_on = max(r["cache_vs_full"]["amax"] for r in tr["tests"] if r["mode"] == "on")
    max_cache_off = max(r["cache_vs_full"]["amax"] for r in tr["tests"] if r["mode"] == "off")

    return {
        "preflight_status": pf["status"],
        "preflight_passed": len(passed_checks),
        "preflight_failed": len(failed_checks),
        "failed_check_names": failed_checks,
        "fixed_len_prefill_repaired": tr["prefill_pass"],
        "cached_vs_full_max_diff_on": max_cache_on,
        "cached_vs_full_max_diff_off": max_cache_off,
        "b4_compact_text_pairs_of_8": b4["both_world_pairs"]["compact_text"],
        "b4_internal_learned_pairs_of_8": b4["both_world_pairs"]["internal_correct"],
        "b4_internal_zero_pairs_of_8": b4["both_world_pairs"]["internal_zero"],
        "b4_internal_noise_pairs_of_8": b4["both_world_pairs"]["internal_noise"],
        "b4_distill_kl_start_end": [b4["distill_kl_history"][0], b4["distill_kl_history"][-1]],
    }


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2, sort_keys=True))
