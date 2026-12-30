"""Offline replay verification for Track A2 (1-slot ambiguous soft superposition vs hard text)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    d = json.loads((HERE / "result.json").read_text())
    assert d["experiment"] == "track_a2_ambiguous_soft_bridge"
    assert d["revision"] == "f72dfe953f534820b0cbbbff63b003fd2d43ced5"
    for site in ("site_0", "site_2"):
        p = d["parity"][site]
        assert p["emb_vs_ids_diff"] == 0.0 and p["tap"] == 0.0
        assert p["identity"] == 0.0 and p["after"] == 0.0 and p["active"] > 0.0

    o = d["test_oracle"]
    assert o["visible_single_oracle"]["both_pairs"] == 32
    assert o["hard_1tok_commit_k0"]["both_pairs"] == 0 and o["hard_1tok_commit_k0"]["correct_rows"] == 32
    assert o["plain_text_2tok_or"]["both_pairs"] == 14 and o["plain_text_2tok_or"]["correct_rows"] == 42
    assert o["blank"]["both_pairs"] == 0 and o["wrong_b0_mix"]["both_pairs"] == 0
    assert o["soft_b2_mix"]["both_pairs"] == 18 and o["soft_b2_mix"]["correct_rows"] == 49
    assert o["soft_b2_emb"]["both_pairs"] == 3 and o["soft_b0_mix"]["both_pairs"] == 5

    sw = d["alpha_sweep"]
    assert sw["0.6"]["soft_b2_mix"]["both_pairs"] == 19 and sw["0.6"]["soft_b2_mix"]["correct_rows"] == 51
    assert sw["0.8"]["soft_b2_mix"]["both_pairs"] == 7 and sw["0.8"]["soft_b0_mix"]["both_pairs"] == 0

    e2e = d["test_e2e"]
    assert e2e["arms"]["hard_argmax_e2e"]["stats"]["both_pairs"] == 0
    assert e2e["arms"]["soft_b2_emb_T1"]["stats"]["both_pairs"] == 3
    assert e2e["step1_summary"]["mean_min_prob_T1"] < 0.02

    print(
        "  soft_superposition: post-B2 mix 18/32 (50/50) & 19/32 (60/40) vs hard 1-tok 0/32 & 2-tok text 14/32; "
        "e2e softmax@E only 3/32 (Step-1 overconfidence min_p=0.0135)"
    )


if __name__ == "__main__":
    main()
