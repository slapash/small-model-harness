"""Offline verification and summary replay for the open-vocabulary native-slot writer study."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def replay():
    data = json.loads((ROOT / "summary.json").read_text(encoding="utf-8"))
    runs = data["runs"]
    b = runs["nativeB30"]
    bfix = runs["nativeBfix30"]
    bc = runs["nativeBcopy30"]

    # Earlier diverse-word natural-language panels failed visible gates and rightly skipped fitting.
    assert b["eligible"] == [] and bfix["eligible"] == []
    assert b["check_2_old"]["both"] == 48 and b["check_2_fresh"]["both"] == 64
    assert bc["eligible"] == ["1", "2"] and bc["stage2_16_dev"]["correct"] == 8

    fit = bc["fit"]
    assert fit["train_words"] == 6144 and fit["parameters"] == 589920
    assert fit["best_val_mse"] < fit["epoch0_val_mse"] and fit["reload_exact"] is True

    # Check 90% transfer & reversal gates and blank-zero controls for all three paths
    t1 = bc["one_token_to_one_slot"]
    t2s = bc["two_token_to_one_slot"]
    t2m = bc["two_token_to_two_slots"]

    assert t1["visible"]["both"] == 128 and t1["blank"]["both"] == 0
    assert t1["writer"]["both"] == 128 and t1["wrong"]["reverse"] == 128
    assert t1["writer"]["both"] > max(t1["raw"]["both"], t1["affine"]["both"])

    assert t2s["visible"]["both"] == 128 and t2s["blank"]["both"] == 0
    assert t2s["writer"]["both"] == 121 and t2s["wrong"]["reverse"] == 121
    assert sum(t2s["writer"]["cells_both"]) == 121
    assert t2s["writer"]["both"] > max(t2s["raw"]["both"], t2s["affine"]["both"])

    assert t2m["span_blank"]["both"] == 0
    assert t2m["span_writer"]["both"] == 128 and t2m["span_wrong"]["reverse"] == 128
    assert t2m["span_writer"]["both"] > t2m["span_raw"]["both"]

    ident = bc["identity_decoding_of_64"]
    assert ident["universe_1tok"] + ident["universe_2tok"] == ident["universe_all"] == 24040

    # Verify follow-up 4-part edge evaluation (same-suffix, check-2 NL, 2-step chain, cached multi-token & print(var))
    edge = json.loads((ROOT / "edge_probe_report.json").read_text(encoding="utf-8"))["tests"]
    ss = edge["same_suffix_2tok"]
    assert ss["visible"]["both"] == 128 and ss["writer_suffix_only_1slot"]["both"] == 0
    assert ss["native_1slot"]["both"] == 128 and ss["writer_1slot"]["both"] == 101 and ss["wrong_1slot"]["reverse"] == 101
    assert ss["writer_2slot"]["both"] == 128 and ss["wrong_2slot"]["reverse"] == 128
    c2 = edge["check2_nl_unseen"]
    assert c2["visible"]["both"] == 63 and c2["native"]["both"] == 61 and c2["writer"]["both"] == 54 and c2["wrong"]["reverse"] == 54
    ch = edge["two_step_latent_chain"]
    assert ch["step1_lookup"]["both"] == 126 and ch["oracle_visible"]["both"] == 128 and ch["oracle_writer_stage2"]["both"] == 0
    cm = edge["cached_multitoken_parity"]
    assert cm["visible_echo_hits"] == 8 and cm["writer_echo_hits"] == 8 and cm["blank_echo_hits"] == 0
    assert cm["visible_total_token_matches"] == 94 and cm["writer_total_token_matches"] == 95
    pv = edge["print_var_defined_check"]
    assert pv["visible"]["both"] == 24 and pv["native"]["both"] == 18 and pv["writer"]["both"] == 0

    # Verify universal mixed-symbol writer fix run (block 0 & block 2, ' A'/' B'/' X'/' Y' held out)
    uf = json.loads((ROOT / "universal_fix_report.json").read_text(encoding="utf-8"))["tests"]
    uch = uf["two_step_latent_chain"]
    assert uch["block0"]["oracle_writer_stage2"]["both"] == 128
    assert uch["block0"]["soft_latent_chain"]["both"] == 127 and uch["block0"]["wrong_soft_chain"]["reverse"] == 127
    assert uch["block2"]["hard_latent_chain"]["both"] == 128 and uch["block2"]["soft_latent_chain"]["both"] == 125
    ucode = uf["code_print_var"]
    assert ucode["selected_form"] == "defined_list_print" and ucode["visible"]["both"] == 31
    assert ucode["writer_b2"]["both"] == 29 and ucode["wrong_b2"]["reverse"] == 29
    assert ucode["writer_b0"]["both"] == 28 and ucode["wrong_b0"]["reverse"] == 28
    assert uf["check2_nl_nonregression"]["writer_b2"]["both"] == 54
    assert uf["same_suffix_2tok_nonregression"]["writer_1slot_b2"]["both"] == 101
    assert uf["same_suffix_2tok_nonregression"]["writer_2slot_b2"]["both"] == 128

    return {
        "check_2_fresh_pairs_of_64": b["check_2_fresh"]["both"],
        "stage2_16_dev_of_8": bc["stage2_16_dev"]["correct"],
        "writer_params": fit["parameters"],
        "writer_train_words": fit["train_words"],
        "one_tok_writer_vs_raw_of_128": [t1["writer"]["both"], t1["raw"]["both"]],
        "two_tok_1slot_writer_vs_raw_of_128": [t2s["writer"]["both"], t2s["raw"]["both"]],
        "two_tok_2slot_writer_vs_raw_of_128": [t2m["span_writer"]["both"], t2m["span_raw"]["both"]],
        "id_1tok_group16_open24k_vocab": [
            ident["one_token"]["group_16"],
            ident["one_token"]["open_24040"],
            ident["one_token"]["vocab_cosine_all_pos"],
        ],
        "id_2tok_group16_open24k_span16k_vocab": [
            ident["two_token"]["group_16"],
            ident["two_token"]["open_24040"],
            ident["two_token"]["same_length_16427"],
            ident["two_token"]["vocab_cosine_all_pos"],
        ],
        "edge_same_suffix_1slot_vs_sufonly_vs_2slot": [
            ss["writer_1slot"]["both"],
            ss["writer_suffix_only_1slot"]["both"],
            ss["writer_2slot"]["both"],
        ],
        "edge_check2_nl_vis_nat_wr_of_64": [c2["visible"]["both"], c2["native"]["both"], c2["writer"]["both"]],
        "edge_cached_echo_and_tok_matches": [cm["writer_echo_hits"], cm["writer_total_token_matches"], cm["visible_total_token_matches"]],
        "edge_chain_oracle_writer_stage2": ch["oracle_writer_stage2"]["both"],
        "edge_print_var_vis_nat_wr_of_32": [pv["visible"]["both"], pv["native"]["both"], pv["writer"]["both"]],
        "universal_chain_b0_soft_and_b2_hard_soft": [
            uch["block0"]["soft_latent_chain"]["both"],
            uch["block2"]["hard_latent_chain"]["both"],
            uch["block2"]["soft_latent_chain"]["both"],
        ],
        "universal_code_print_vis_b0_b2_of_32": [
            ucode["visible"]["both"],
            ucode["writer_b0"]["both"],
            ucode["writer_b2"]["both"],
        ],
    }


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2, sort_keys=True))
