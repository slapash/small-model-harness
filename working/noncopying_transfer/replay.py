"""Offline replay verification for Track A1 (non-copying transfer & GPU latency vs plain text)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    d = json.loads((HERE / "result.json").read_text())
    assert d["experiment"] == "track_a1_noncopying_transfer"
    assert d["revision"] == "f72dfe953f534820b0cbbbff63b003fd2d43ced5"
    for tname, p in d["parity"].items():
        for site in ("site_0", "site_2"):
            assert p[site]["tap"] == 0.0 and p[site]["identity"] == 0.0
            assert p[site]["after"] == 0.0 and p[site]["early_exit_diff"] == 0.0
            assert p[site]["active"] > 0.0

    # Verify code_lint_2tok stopped cleanly at dev_visible_gate
    c = d["tasks"]["code_lint_2tok"]
    assert c["verdict"] == "dev_visible_gate" and c["test_stats"] is None

    # Verify tool_compare & nl_semantic from saved test_obs
    for tname, exp_vis, exp_b0, exp_b2, exp_s0 in [
        ("tool_compare", 32, 32, 32, 0),
        ("nl_semantic", 29, 26, 25, 25),
    ]:
        t = d["tasks"][tname]
        assert t["verdict"] == "pass"
        st = t["test_stats"]
        assert st["visible"]["both_pairs"] == exp_vis
        assert st["native_b0"]["both_pairs"] == exp_vis
        assert st["bos_b0"]["both_pairs"] == exp_b0
        assert st["bos_b2"]["both_pairs"] == exp_b2
        assert st["bos_b0_single"]["both_pairs"] == exp_s0
        assert st["blank"]["both_pairs"] == 0
        assert st["wrong_bos_b0"]["both_pairs"] == 0
        assert st["wrong_bos_b0"]["both_rev_pairs"] == exp_b0
        # Re-check exact mirror between bos_b0 and wrong_bos_b0 from raw test_obs
        obs_b0 = t["test_obs"]["bos_b0"]
        obs_wrg = t["test_obs"]["wrong_bos_b0"]
        assert obs_wrg == [obs_b0[i ^ 1] for i in range(len(obs_b0))]

    cl = d["cached_tail_and_latency"]
    assert cl["cached_accuracy"]["tool_compare"]["max_plain_cache_vs_uncached_diff"] == 0.0
    assert cl["cached_accuracy"]["tool_compare"]["bos_b0_cached_tail"]["both_pairs"] == 32
    assert cl["cached_accuracy"]["nl_semantic"]["bos_b0_cached_tail"]["both_pairs"] == 22
    lat = cl["latency"]
    assert lat["bos_b0_uncached"]["median_ms"] > lat["plain_uncached"]["median_ms"]
    assert lat["bos_b0_cached_tail_excl_clone"]["median_ms"] > lat["plain_cached_tail_excl_clone"]["median_ms"]
    print(
        f"  noncopying_transfer: tool_compare 32/32 (single0 0/32); nl_semantic 26/32 (vis 29); "
        f"cached_tail 32/32 & 22/32; lat {lat['plain_cached_tail_excl_clone']['median_ms']:.1f} vs {lat['bos_b0_cached_tail_excl_clone']['median_ms']:.1f} ms"
    )


if __name__ == "__main__":
    main()
