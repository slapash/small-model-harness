"""Measured pass runner for B3-T: verifies freeze, generates raw predictions, calls score.py, aggregates.

No model inference, no network, no real tool execution. Deterministic offline Python only.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import subprocess
import sys
import time
import traceback
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from policies import (  # noqa: E402
    constant_wait_predict,
    nearest_predict,
    position_first_tool_predict,
    rule_predict,
)
from public import validate_action  # noqa: E402

DATA = BASE / "data"
OUT = BASE / "out"
OUT.mkdir(parents=True, exist_ok=True)
CONFIG = json.loads((BASE / "experiment_config.json").read_text())
SEEDS = CONFIG["seeds"]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_freeze():
    mpath = BASE / "freeze_manifest.json"
    if not mpath.exists():
        raise RuntimeError("freeze_manifest.json missing; run freeze.py before evaluation")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    bad = []
    checked = 0
    for rel, expected in sorted(manifest.get("files", {}).items()):
        p = BASE / rel
        if not p.exists():
            bad.append({"path": rel, "error": "missing"})
            continue
        actual = sha256_file(p)
        checked += 1
        if actual != expected:
            bad.append({"path": rel, "expected": expected, "actual": actual})
    if bad:
        raise RuntimeError(f"freeze hash mismatch ({len(bad)} files): {bad[:5]}")
    return {"manifest_path": "freeze_manifest.json",
            "manifest_sha256": sha256_file(mpath),
            "files_checked": checked,
            "mismatches": 0}


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def bootstrap_bool(values, seed, resamples):
    """Percentile bootstrap CI for the mean of booleans over independent groups."""
    n = len(values)
    rng = random.Random(seed)
    means = []
    for _ in range(resamples):
        s = 0
        for _ in range(n):
            s += 1 if values[rng.randrange(n)] else 0
        means.append(s / n)
    means.sort()
    lo = means[int(0.025 * (resamples - 1))]
    hi = means[int(0.975 * (resamples - 1))]
    return {"mean": sum(1 for v in values if v) / n, "lo95": lo, "hi95": hi, "n_groups": n}


def bootstrap_diff(a, b, seed, resamples):
    """Paired bootstrap CI for mean(a)-mean(b) over paired independent groups."""
    n = len(a)
    rng = random.Random(seed)
    diffs = []
    for _ in range(resamples):
        s = 0
        for _ in range(n):
            i = rng.randrange(n)
            s += (1 if a[i] else 0) - (1 if b[i] else 0)
        diffs.append(s / n)
    diffs.sort()
    lo = diffs[int(0.025 * (resamples - 1))]
    hi = diffs[int(0.975 * (resamples - 1))]
    return {"mean_diff": sum((1 if x else 0) - (1 if y else 0) for x, y in zip(a, b)) / n,
            "lo95": lo, "hi95": hi, "n_groups": n}


def mcnemar_exact(a, b):
    """Two-sided exact McNemar p-value for paired booleans (small-sample sign test)."""
    n10 = sum(1 for x, y in zip(a, b) if x and not y)
    n01 = sum(1 for x, y in zip(a, b) if not x and y)
    n = n10 + n01
    if n == 0:
        return {"discordant": 0, "n10": 0, "n01": 0, "p_two_sided": 1.0}
    k = min(n10, n01)
    p = 0.0
    for i in range(0, k + 1):
        p += math.comb(n, i) * (0.5 ** n)
    p = min(1.0, 2.0 * p)
    return {"discordant": n, "n10": n10, "n01": n01, "p_two_sided": p}


def predictor_action(predictor, state, indices):
    if predictor == "constant_wait":
        return constant_wait_predict(state), None
    if predictor == "position_first_tool":
        return position_first_tool_predict(state), None
    if predictor == "rule":
        return rule_predict(state), None
    if predictor in ("B", "C", "D"):
        return nearest_predict(state, indices[predictor], disabled=False, k=CONFIG["retrieval_k"],
                               log_top=CONFIG["retrieval_log_top"])
    if predictor == "retrieval_disabled":
        action, meta = nearest_predict(state, indices["C"], disabled=True, k=CONFIG["retrieval_k"],
                                       log_top=CONFIG["retrieval_log_top"])
        return action, meta
    raise ValueError(f"unknown predictor {predictor!r}")


def main():
    t_start = time.perf_counter()
    freeze_info = verify_freeze()
    inputs_rows = read_jsonl(DATA / "public_inputs.jsonl")
    gold_rows = read_jsonl(DATA / "gold.jsonl")
    gold_by_token = {r["case_token"]: r for r in gold_rows}
    assert len(inputs_rows) == 48 and len(gold_rows) == 48
    indices = {
        "B": read_jsonl(DATA / "index_B.jsonl"),
        "C": read_jsonl(DATA / "index_C.jsonl"),
        "D": read_jsonl(DATA / "index_D.jsonl"),
    }
    try:
        index_stats_input = json.loads((DATA / "index_stats.json").read_text())
    except Exception:
        index_stats_input = {}

    # Remove stale raw to ensure this run's raw.jsonl is incremental from scratch.
    raw_path = OUT / "raw.jsonl"
    if raw_path.exists():
        raw_path.unlink()

    predicted = 0
    timings = {}
    with open(raw_path, "w", encoding="utf-8") as raw_f:
        for predictor in CONFIG["expected_predictors"]:
            tp0 = time.perf_counter()
            for row in inputs_rows:
                token = row["case_token"]
                state = row["public_state"]
                action, meta = predictor_action(predictor, state, indices)
                val = validate_action(state, action)
                triggered = not val["valid"]
                revised = None
                if triggered:
                    revised = rule_predict(state)
                rec = {
                    "predictor": predictor,
                    "case_token": token,
                    "first_response": action,
                    "revision_triggered": triggered,
                    "revised_response": revised,
                }
                if triggered:
                    rec["revision_reason"] = {
                        "schema_reasons": val.get("schema_reasons", []),
                        "state_reasons": val.get("state_reasons", []),
                    }
                if meta is not None:
                    rec["retrieval"] = meta
                raw_f.write(json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n")
                raw_f.flush()
                predicted += 1
            timings[predictor] = time.perf_counter() - tp0
    raw_write_seconds = time.perf_counter() - t_start

    # Standalone scorer is invoked as an external offline process for each predictor.
    scorer_log = []
    score_objs = {}
    for predictor in CONFIG["expected_predictors"]:
        score_path = OUT / f"score_{predictor}.json"
        cmd = [
            sys.executable, str(BASE / "score.py"),
            "--inputs", str(DATA / "public_inputs.jsonl"),
            "--gold", str(DATA / "gold.jsonl"),
            "--raw", str(raw_path),
            "--predictor", predictor,
            "--out", str(score_path),
            "--expected-pairs", "24",
        ]
        ts = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(BASE))
        secs = time.perf_counter() - ts
        scorer_log.append({
            "predictor": predictor,
            "cmd": cmd,
            "returncode": proc.returncode,
            "seconds": secs,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
            "score_path": str(score_path.relative_to(BASE)),
        })
        if proc.returncode != 0:
            raise RuntimeError(f"scorer rejected predictor {predictor}: {proc.stderr.strip()}")
        obj = json.loads(score_path.read_text(encoding="utf-8"))
        if not obj.get("complete"):
            raise RuntimeError(f"scorer result incomplete for {predictor}")
        if obj["n_rows"] != 48 or obj["n_pairs"] != 24:
            raise RuntimeError(f"scorer count mismatch for {predictor}")
        score_objs[predictor] = obj
    write_json(OUT / "scorer_commands.json", {"commands": scorer_log})

    # Pair-level vectors for paired comparisons and uncertainty.
    pair_ids = [p["pair_id"] for p in score_objs["rule"]["pairs"]]
    assert len(pair_ids) == 24 and len(set(pair_ids)) == 24
    vectors_first = {}
    vectors_final = {}
    for pred, obj in score_objs.items():
        by_pair = {p["pair_id"]: p for p in obj["pairs"]}
        vectors_first[pred] = [bool(by_pair[pid]["first_both_correct"]) for pid in pair_ids]
        vectors_final[pred] = [bool(by_pair[pid]["final_both_correct"]) for pid in pair_ids]

    # Verify disable -> baseline behavior: retrieval_disabled must equal rule on every row.
    rule_obj = score_objs["rule"]
    dis_obj = score_objs["retrieval_disabled"]
    dis_rule_identical = (
        vectors_first["retrieval_disabled"] == vectors_first["rule"]
        and vectors_final["retrieval_disabled"] == vectors_final["rule"]
        and all(
            (a["first_exact"] == b["first_exact"] and a["final_exact"] == b["final_exact"]
             and a["first_valid"] == b["first_valid"] and a["first_legal_but_wrong"] == b["first_legal_but_wrong"])
            for a, b in zip(dis_obj["rows"], rule_obj["rows"])
        )
    )
    if not dis_rule_identical:
        raise RuntimeError("retrieval_disabled did not reproduce rule baseline row-for-row")

    controls = ["constant_wait", "position_first_tool", "rule", "B", "D"]
    paired_vs_c = {}
    for ctrl in controls:
        w = sum(1 for c, o in zip(vectors_first["C"], vectors_first[ctrl]) if c and not o)
        l = sum(1 for c, o in zip(vectors_first["C"], vectors_first[ctrl]) if (not c) and o)
        t = 24 - w - l
        wf = sum(1 for c, o in zip(vectors_final["C"], vectors_final[ctrl]) if c and not o)
        lf = sum(1 for c, o in zip(vectors_final["C"], vectors_final[ctrl]) if (not c) and o)
        tf = 24 - wf - lf
        paired_vs_c[ctrl] = {
            "first": {
                "wins": w, "losses": l, "ties": t, "net_groups": w - l,
                "pair_first_both_correct_C": score_objs["C"]["primary"]["pair_first_both_correct"],
                "pair_first_both_correct_control": score_objs[ctrl]["primary"]["pair_first_both_correct"],
                "bootstrap_diff_ci95": bootstrap_diff(vectors_first["C"], vectors_first[ctrl],
                                                      SEEDS["bootstrap"], CONFIG["bootstrap_resamples"]),
                "mcnemar_exact": mcnemar_exact(vectors_first["C"], vectors_first[ctrl]),
            },
            "final": {
                "wins": wf, "losses": lf, "ties": tf, "net_groups": wf - lf,
                "pair_final_both_correct_C": score_objs["C"]["primary"]["pair_final_both_correct"],
                "pair_final_both_correct_control": score_objs[ctrl]["primary"]["pair_final_both_correct"],
                "bootstrap_diff_ci95": bootstrap_diff(vectors_final["C"], vectors_final[ctrl],
                                                      SEEDS["bootstrap"], CONFIG["bootstrap_resamples"]),
            },
        }

    all_preds = list(CONFIG["expected_predictors"])
    pairwise_first = {}
    for i, pa in enumerate(all_preds):
        for pb in all_preds[i + 1:]:
            w = sum(1 for a, b in zip(vectors_first[pa], vectors_first[pb]) if a and not b)
            l = sum(1 for a, b in zip(vectors_first[pa], vectors_first[pb]) if (not a) and b)
            t = 24 - w - l
            pairwise_first[f"{pa}_vs_{pb}"] = {"wins": w, "losses": l, "ties": t, "net_groups": w - l}

    # Family aggregated breakdown across predictors.
    families = sorted({r["family"] for r in gold_rows})
    family_breakdown = {}
    for fam in families:
        family_breakdown[fam] = {}
        for pred in all_preds:
            fb = score_objs[pred]["family_breakdown"].get(fam, {})
            family_breakdown[fam][pred] = {
                "pairs": fb.get("pairs", 0),
                "pair_first_both_correct": fb.get("pair_first_both_correct", 0),
                "pair_final_both_correct": fb.get("pair_final_both_correct", 0),
                "row_first_exact": fb.get("row_first_exact", 0),
                "row_final_exact": fb.get("row_final_exact", 0),
                "first_legal_but_wrong": fb.get("first_legal_but_wrong", 0),
                "first_spurious_calls": fb.get("first_spurious_calls", 0),
            }

    # Retrieval logging summary from raw (all IDs logged in raw).
    raw_rows = read_jsonl(raw_path)
    retrieval_summary = {}
    for pred in ("B", "C", "D", "retrieval_disabled"):
        rr = [r for r in raw_rows if r["predictor"] == pred]
        sel = Counter((r.get("retrieval") or {}).get("selected_exemplar_id") for r in rr)
        retrieved_ids = Counter()
        for r in rr:
            for item in ((r.get("retrieval") or {}).get("retrieved") or []):
                retrieved_ids[item.get("exemplar_id")] += 1
        retrieval_summary[pred] = {
            "index_size": len(indices[pred]) if pred in indices else len(indices["C"]),
            "rows_with_meta": sum(1 for r in rr if "retrieval" in r),
            "disabled": pred == "retrieval_disabled",
            "fallback_used_count": sum(1 for r in rr if (r.get("retrieval") or {}).get("fallback_used")),
            "selected_exemplar_counts": dict(sorted(sel.items(), key=lambda kv: str(kv[0]))),
            "retrieved_topk_counts": dict(sorted(retrieved_ids.items(), key=lambda kv: str(kv[0]))),
        }

    write_json(OUT / "index_stats.json", {
        "input_declared": index_stats_input,
        "runtime": retrieval_summary,
        "index_sizes": {k: len(v) for k, v in indices.items()},
        "note": "Per-row retrieved exemplar IDs, scores, selected IDs and binding maps are logged in out/raw.jsonl.",
    })

    # Predictor summaries.
    predictor_summaries = {}
    for pred, obj in score_objs.items():
        first = obj["first"]
        final = obj["final"]
        revised = obj["revised"]
        predictor_summaries[pred] = {
            "primary": obj["primary"],
            "first": {
                "row_exact_accuracy": first["exact_accuracy"],
                "pair_first_both_correct": first["pair_both_correct"],
                "pair_first_both_correct_accuracy": first["pair_both_correct_accuracy"],
                "accepted_rows": first["accepted_rows"],
                "decision_coverage": first["decision_coverage"],
                "legal_but_wrong_rows": first["legal_but_wrong_rows"],
                "false_accept_rate_among_accepted": first["false_accept_rate_among_accepted"],
                "abstention_rows": first["abstention_rows"],
                "invalid_rows": first["invalid_rows"],
                "syntax_invalid_rows": first["syntax_invalid_rows"],
                "schema_invalid_rows": first["schema_invalid_rows"],
                "state_invalid_rows": first["state_invalid_rows"],
                "spurious_calls_on_no_call_or_clarify": first["spurious_calls_on_no_call_or_clarify"],
                "wrong_tool_rows": first["wrong_tool_rows"],
                "wrong_handle_rows": first["wrong_handle_rows"],
                "wrong_direction_rows": first["wrong_direction_rows"],
            },
            "revised": revised,
            "final": {
                "row_exact_accuracy": final["exact_accuracy"],
                "pair_final_both_correct": final["pair_both_correct"],
                "pair_final_both_correct_accuracy": final["pair_both_correct_accuracy"],
                "accepted_rows": final["accepted_rows"],
                "decision_coverage": final["decision_coverage"],
                "legal_but_wrong_rows": final["legal_but_wrong_rows"],
                "false_accept_rate_among_accepted": final["false_accept_rate_among_accepted"],
                "abstention_rows": final["abstention_rows"],
                "invalid_rows": final["invalid_rows"],
                "spurious_calls_on_no_call_or_clarify": final["spurious_calls_on_no_call_or_clarify"],
                "revision_rate": final["revision_rate"],
            },
        }

    # Gate and verdict.
    rule_first_both = score_objs["rule"]["primary"]["pair_first_both_correct"]
    ceiling = rule_first_both == 24
    c_over_b = score_objs["C"]["primary"]["pair_first_both_correct"] - score_objs["B"]["primary"]["pair_first_both_correct"]
    c_over_rule = score_objs["C"]["primary"]["pair_first_both_correct"] - rule_first_both
    c_over_d = score_objs["C"]["primary"]["pair_first_both_correct"] - score_objs["D"]["primary"]["pair_first_both_correct"]
    c_spurious = score_objs["C"]["first"]["spurious_calls_on_no_call_or_clarify"]
    rule_spurious = score_objs["rule"]["first"]["spurious_calls_on_no_call_or_clarify"]
    gate_conditions = {
        "net_groups_C_over_B_ge_3": c_over_b >= 3,
        "net_groups_C_over_rule_ge_3": c_over_rule >= 3,
        "C_beats_D_strictly": c_over_d > 0,
        "C_no_more_spurious_calls_than_rule": c_spurious <= rule_spurious,
    }
    if ceiling:
        verdict = "ceiling_reached_rule_solves_all_pairs_retrieval_not_advanced"
    elif all(gate_conditions.values()):
        verdict = "promising_offline_small_model_exercise_only"
    else:
        verdict = "not_supported_negative_result"
    gate = {
        "rule_ceiling": ceiling,
        "rule_first_pair_both_correct": rule_first_both,
        "rule_first_pair_both_accuracy": rule_first_both / 24,
        "C_first_pair_both_correct": score_objs["C"]["primary"]["pair_first_both_correct"],
        "B_first_pair_both_correct": score_objs["B"]["primary"]["pair_first_both_correct"],
        "D_first_pair_both_correct": score_objs["D"]["primary"]["pair_first_both_correct"],
        "net_groups_C_over_B": c_over_b,
        "net_groups_C_over_rule": c_over_rule,
        "net_groups_C_over_D": c_over_d,
        "C_first_spurious_calls": c_spurious,
        "rule_first_spurious_calls": rule_spurious,
        "conditions": gate_conditions,
        "promotion_boolean": bool((not ceiling) and all(gate_conditions.values())),
        "verdict": verdict,
        "note": "Offline deterministic simulator only; not an LFM3 score, not internal writes, not adapter training.",
    }

    elapsed = time.perf_counter() - t_start
    metrics = {
        "experiment_id": CONFIG["experiment_id"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "freeze": freeze_info,
        "config": CONFIG,
        "limits": {
            "offline_standard_library_only": True,
            "model_inference": False,
            "model_training": False,
            "external_tools_executed": False,
            "simulator": "deterministic read-only tool simulator, original simulation only",
            "small_sample": "24 independent paired groups (48 states); bootstrap CIs are descriptive, not a population claim",
        },
        "eval_counts": {"rows": len(inputs_rows), "pairs": 24, "families": len(families),
                        "source_families_total": 42},
        "timings_seconds": {
            "raw_generation_all_predictors": raw_write_seconds,
            "per_predictor_raw_seconds": timings,
            "total_evaluate_seconds": elapsed,
        },
        "index_stats_input": index_stats_input,
        "index_stats_runtime": retrieval_summary,
        "disable_to_baseline_identical": dis_rule_identical,
        "predictors": predictor_summaries,
        "paired_vs_C": paired_vs_c,
        "pairwise_first": pairwise_first,
        "family_breakdown": family_breakdown,
        "uncertainty": {
            "bootstrap_resamples": CONFIG["bootstrap_resamples"],
            "bootstrap_seed": SEEDS["bootstrap"],
            "C_pair_first_both_accuracy_ci95": bootstrap_bool(vectors_first["C"], SEEDS["bootstrap"],
                                                             CONFIG["bootstrap_resamples"]),
            "C_pair_final_both_accuracy_ci95": bootstrap_bool(vectors_final["C"], SEEDS["bootstrap"],
                                                             CONFIG["bootstrap_resamples"]),
            "rule_pair_first_both_accuracy_ci95": bootstrap_bool(vectors_first["rule"], SEEDS["bootstrap"],
                                                                CONFIG["bootstrap_resamples"]),
            "paired_net_over_B_ci95": bootstrap_diff(vectors_first["C"], vectors_first["B"],
                                                     SEEDS["bootstrap"], CONFIG["bootstrap_resamples"]),
            "paired_net_over_rule_ci95": bootstrap_diff(vectors_first["C"], vectors_first["rule"],
                                                        SEEDS["bootstrap"], CONFIG["bootstrap_resamples"]),
            "paired_net_over_D_ci95": bootstrap_diff(vectors_first["C"], vectors_first["D"],
                                                     SEEDS["bootstrap"], CONFIG["bootstrap_resamples"]),
            "note": "Paired group-level bootstrap; small-sample CIs are wide and descriptive only.",
        },
        "gate": gate,
        "scorer_commands": [str(Path(x["score_path"])) for x in scorer_log],
        "artifacts": {
            "raw": "out/raw.jsonl",
            "metrics": "out/metrics.json",
            "scores": {p: f"out/score_{p}.json" for p in all_preds},
            "scorer_commands": "out/scorer_commands.json",
            "freeze_manifest": "freeze_manifest.json",
        },
    }
    write_json(OUT / "metrics.json", metrics)
    print(json.dumps({
        "complete": True,
        "verdict": verdict,
        "rule_first_pair_both": rule_first_both,
        "C_first_pair_both": gate["C_first_pair_both_correct"],
        "B_first_pair_both": gate["B_first_pair_both_correct"],
        "D_first_pair_both": gate["D_first_pair_both_correct"],
        "condition_winners": {
            "constant_wait": score_objs["constant_wait"]["primary"]["pair_first_both_correct"],
            "position_first_tool": score_objs["position_first_tool"]["primary"]["pair_first_both_correct"],
            "retrieval_disabled": score_objs["retrieval_disabled"]["primary"]["pair_first_both_correct"],
        },
        "gate_conditions": gate_conditions,
        "disable_to_baseline_identical": dis_rule_identical,
        "elapsed_seconds": elapsed,
        "metrics": "out/metrics.json",
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        OUT.mkdir(parents=True, exist_ok=True)
        write_json(OUT / "gate_failure.json", {
            "complete": False,
            "stage": "measured_pass_gate_failure",
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "note": "Stopped; preserved any incremental out/raw.jsonl and no complete score claimed.",
        })
        print(f"GATE FAILURE: {exc}", file=sys.stderr)
        sys.exit(2)
