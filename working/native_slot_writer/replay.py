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
    }


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2, sort_keys=True))
