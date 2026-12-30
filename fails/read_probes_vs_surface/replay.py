"""Offline replay verification for Track B (internal read/routing probes vs free surface logits)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    d = json.loads((HERE / "result.json").read_text())
    assert d["experiment"] == "track_b_internal_read_probes"
    assert d["revision"] == "f72dfe953f534820b0cbbbff63b003fd2d43ced5"

    b1 = d["task_b1_error_detection"]
    # Verify honest negative on B1: val-selected probe (L6) and combined probe trail free surface_lr_all6
    assert b1["best_val_layer"] == 6
    assert b1["surface_baselines"]["surface_lr_all6"]["test_auroc"] == 0.6927
    assert b1["layer_probes"]["L6"]["test_auroc"] == 0.5759
    assert b1["layer_probes"]["L12"]["test_auroc"] == 0.6819
    assert b1["layer_probes"]["L22"]["test_auroc"] == 0.7473
    assert b1["combined_bestL_pca16_plus_surface"]["test_auroc"] == 0.6298
    assert 0.40 <= b1["shuffled_label_null"]["test_auroc"] <= 0.60

    b2 = d["task_b2_unseen_domain_tool_router"]
    assert b2["zero_shot_prompt_router_test"]["greedy_acc"] == 0.3125
    assert b2["surface_baselines"]["full_entropy_test_auroc"] == 1.0
    assert b2["layer_probes"]["L12"]["test_auroc"] == 1.0
    assert b2["layer_probes"]["L12"]["test_acc_at_val_thresh"] == 1.0
    assert b2["prompt_length_only_test_auroc"] == 0.6906

    print(
        "  read_probes_vs_surface: B1 err-detect val-selected L6 0.576 < surface_lr 0.693 (L12 0.682, L22 0.747); "
        "B2 unseen-domain L12 100% vs zero-shot 31.3% (confound: full_entropy also 1.000 & 1-vs-2 number cue)"
    )


if __name__ == "__main__":
    main()
