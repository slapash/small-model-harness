"""Standalone offline scorer for LFM3-B3-M-1229.

Rejects incomplete input as a complete score.
Parses strictly: requires finish_reason == 'stop' and exactly one final line `FINAL: <integer>`
with no trailing prose, no extra FINAL lines, and no cutoffs.
Separates INVALID from ABSTENTION, accuracy from syntax, and first response (A) from revised (E).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from dataset import build_eval_pairs, cheap_text_number_rule

FINAL_LINE_RE = re.compile(r"^FINAL:\s*(-?\d+)\s*$")
ANY_FINAL_RE = re.compile(r"(?im)^\s*FINAL\s*:")
ABSTAIN_RE = re.compile(r"(?i)\b(cannot determine|insufficient information|abstain|unknown|not enough information)\b")


def parse_final_integer(raw_text: str, finish_reason: str) -> Dict[str, Optional[object]]:
    """Strict output contract parser:
    - Rejects cutoffs (finish_reason != 'stop').
    - Allows work lines before the final line.
    - Requires EXACTLY ONE `FINAL:` line and it must be the LAST non-empty line, matching `FINAL: <integer>`.
    - Rejects extra FINAL lines, trailing prose, or non-integer payloads.
    - Separates INVALID from ABSTENTION.
    """
    text = (raw_text or "").strip()
    if finish_reason != "stop":
        return {"value": None, "status": "INVALID", "reason": f"cutoff_{finish_reason}", "syntax_ok": False}
    if not text:
        return {"value": None, "status": "INVALID", "reason": "empty", "syntax_ok": False}

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    final_lines = [i for i, ln in enumerate(lines) if ANY_FINAL_RE.match(ln)]

    if len(final_lines) == 0:
        if ABSTAIN_RE.search(text):
            return {"value": None, "status": "ABSTENTION", "reason": "abstention_no_final", "syntax_ok": False}
        return {"value": None, "status": "INVALID", "reason": "missing_final", "syntax_ok": False}

    if len(final_lines) > 1:
        return {"value": None, "status": "INVALID", "reason": "multiple_final_lines", "syntax_ok": False}

    if final_lines[0] != len(lines) - 1:
        return {"value": None, "status": "INVALID", "reason": "trailing_prose_after_final", "syntax_ok": False}

    m = FINAL_LINE_RE.match(lines[-1])
    if not m:
        return {"value": None, "status": "INVALID", "reason": "malformed_final_line", "syntax_ok": False}

    return {"value": int(m.group(1)), "status": "VALID", "reason": "ok", "syntax_ok": True}


def paired_sign_pvalue(wins: int, losses: int) -> float:
    """Exact two-sided binomial sign test p-value for paired wins vs losses."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def paired_bootstrap_diff(vec_a: List[int], vec_b: List[int], n_boot: int = 5000, seed: int = 42) -> Dict[str, float]:
    a = np.array(vec_a, dtype=np.float64)
    b = np.array(vec_b, dtype=np.float64)
    d = a - b
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    return {
        "diff_groups": int(d.sum()),
        "diff_rate": round(float(d.mean()), 4),
        "ci95_lo": round(float(np.percentile(means, 2.5)), 4),
        "ci95_hi": round(float(np.percentile(means, 97.5)), 4),
    }


def score_b3(raw_rows: List[dict], keys: Dict[str, dict], require_complete: bool = True) -> dict:
    expected_arms = ("A", "B", "C", "D", "E")
    expected_cases = sorted(keys.keys())
    expected_pairs = sorted({k["pair_id"] for k in keys.values()})

    # Index by (arm, case_id) and reject duplicates or incomplete sets
    by_ac: Dict[Tuple[str, str], dict] = {}
    duplicates = 0
    for r in raw_rows:
        if r.get("is_smoke"):
            continue
        k = (r["arm"], r["case_id"])
        if k in by_ac:
            duplicates += 1
            if require_complete:
                raise ValueError(f"Duplicate measured record for {k}")
        by_ac[k] = r

    missing = [(a, c) for a in expected_arms for c in expected_cases if (a, c) not in by_ac]
    if require_complete and missing:
        raise ValueError(f"Incomplete input: missing {len(missing)} measured records (first 5: {missing[:5]})")

    # Parse and score every row
    parsed: Dict[Tuple[str, str], dict] = {}
    for (arm, cid), r in by_ac.items():
        p = parse_final_integer(r.get("raw_response", ""), r.get("finish_reason", ""))
        gold = keys[cid]["answer"]
        correct = bool(p["syntax_ok"] and p["value"] == gold)
        parsed[(arm, cid)] = {
            **p,
            "gold": gold,
            "correct": correct,
            "prompt_tokens": int(r.get("prompt_tokens", 0)),
            "completion_tokens": int(r.get("completion_tokens", 0)),
            "latency_ms": float(r.get("latency_ms", 0.0)),
        }

    # Per-arm aggregates (pairs + rows + syntax + invalid/abstention + cost)
    arms_summary = {}
    pair_vecs: Dict[str, List[int]] = {}
    for arm in expected_arms:
        pvec = []
        fam_pairs: Dict[str, List[int]] = {}
        row_ok = syntax_ok = invalid = abstain = valid_wrong = 0
        tot_prompt_tok = tot_comp_tok = 0
        tot_ms = 0.0

        for pid in expected_pairs:
            c0, c1 = f"{pid}_w0", f"{pid}_w1"
            r0, r1 = parsed[(arm, c0)], parsed[(arm, c1)]
            both = int(r0["correct"] and r1["correct"])
            pvec.append(both)
            fam = keys[c0]["family"]
            fam_pairs.setdefault(fam, []).append(both)

            for r, cid in ((r0, c0), (r1, c1)):
                row_ok += int(r["correct"])
                syntax_ok += int(r["syntax_ok"])
                invalid += int(r["status"] == "INVALID")
                abstain += int(r["status"] == "ABSTENTION")
                valid_wrong += int(r["syntax_ok"] and not r["correct"])
                # For E (two-turn A+E), include BOTH A and E costs!
                if arm == "E":
                    ra = parsed[("A", cid)]
                    tot_prompt_tok += r["prompt_tokens"] + ra["prompt_tokens"]
                    tot_comp_tok += r["completion_tokens"] + ra["completion_tokens"]
                    tot_ms += r["latency_ms"] + ra["latency_ms"]
                else:
                    tot_prompt_tok += r["prompt_tokens"]
                    tot_comp_tok += r["completion_tokens"]
                    tot_ms += r["latency_ms"]

        pair_vecs[arm] = pvec
        n_pairs_ok = sum(pvec)
        tot_tok = tot_prompt_tok + tot_comp_tok
        arms_summary[arm] = {
            "both_world_pairs": f"{n_pairs_ok}/{len(expected_pairs)}",
            "both_world_pairs_int": n_pairs_ok,
            "both_world_rate": round(n_pairs_ok / len(expected_pairs), 4),
            "row_correct": f"{row_ok}/{len(expected_cases)}",
            "row_acc": round(row_ok / len(expected_cases), 4),
            "syntax_valid": f"{syntax_ok}/{len(expected_cases)}",
            "valid_wrong": valid_wrong,
            "invalid": invalid,
            "abstention": abstain,
            "family_pairs": {f: f"{sum(v)}/{len(v)}" for f, v in sorted(fam_pairs.items())},
            "mean_prompt_tokens": round(tot_prompt_tok / len(expected_cases), 1),
            "total_tokens": tot_tok,
            "total_latency_s": round(tot_ms / 1000.0, 2),
            "tokens_per_correct_row": round(tot_tok / row_ok, 1) if row_ok > 0 else None,
            "latency_s_per_correct_row": round((tot_ms / 1000.0) / row_ok, 2) if row_ok > 0 else None,
            "tokens_per_correct_pair": round(tot_tok / n_pairs_ok, 1) if n_pairs_ok > 0 else None,
            "latency_s_per_correct_pair": round((tot_ms / 1000.0) / n_pairs_ok, 2) if n_pairs_ok > 0 else None,
        }

    # Paired comparisons: C vs A, B, D, E at the 12-group level
    comparisons = {}
    for other in ("A", "B", "D", "E"):
        vc, vo = pair_vecs["C"], pair_vecs[other]
        wins = sum(1 for a, b in zip(vc, vo) if a == 1 and b == 0)
        losses = sum(1 for a, b in zip(vc, vo) if a == 0 and b == 1)
        ties = sum(1 for a, b in zip(vc, vo) if a == b)
        comparisons[f"C_vs_{other}"] = {
            "wins": wins, "losses": losses, "ties": ties,
            "net_groups": wins - losses,
            "exact_sign_p": round(paired_sign_pvalue(wins, losses), 4),
            "bootstrap": paired_bootstrap_diff(vc, vo),
        }

    # Conversion & regression analysis (both row-level and pair-level!)
    a_wrong_e_right_rows = [cid for cid in expected_cases if (not parsed[("A", cid)]["correct"]) and parsed[("E", cid)]["correct"]]
    conv_rows = [cid for cid in a_wrong_e_right_rows if parsed[("C", cid)]["correct"]]
    reg_rows = [cid for cid in expected_cases if parsed[("A", cid)]["correct"] and (not parsed[("C", cid)]["correct"])]

    a_wrong_e_right_pairs = [pid for pid, a, e in zip(expected_pairs, pair_vecs["A"], pair_vecs["E"]) if a == 0 and e == 1]
    conv_pairs = [pid for pid, a, e, c in zip(expected_pairs, pair_vecs["A"], pair_vecs["E"], pair_vecs["C"]) if a == 0 and e == 1 and c == 1]
    reg_pairs = [pid for pid, a, c in zip(expected_pairs, pair_vecs["A"], pair_vecs["C"]) if a == 1 and c == 0]

    # Cheap baselines (computed offline from raw question strings)
    eval_pairs = build_eval_pairs()
    rule_pvec = [
        int(cheap_text_number_rule(p["w0"]["question"]) == p["w0"]["answer"]
            and cheap_text_number_rule(p["w1"]["question"]) == p["w1"]["answer"])
        for p in eval_pairs
    ]
    rule_row_ok = sum(
        int(cheap_text_number_rule(p[w]["question"]) == p[w]["answer"])
        for p in eval_pairs for w in ("w0", "w1")
    )

    # Prompt token-length matching check for B, C, D
    b_pt = arms_summary["B"]["mean_prompt_tokens"]
    c_pt = arms_summary["C"]["mean_prompt_tokens"]
    d_pt = arms_summary["D"]["mean_prompt_tokens"]
    bcd_min = min(b_pt, c_pt, d_pt)
    bcd_max = max(b_pt, c_pt, d_pt)
    bcd_pct_diff = round(((bcd_max - bcd_min) / max(bcd_min, 1.0)) * 100.0, 2)

    # Promising-result gate check (per AGY.md):
    # C net >= +2 both-world groups vs EACH of A and B, C > D, C >= E, and >= 1 conversion
    c_n = arms_summary["C"]["both_world_pairs_int"]
    promising = bool(
        comparisons["C_vs_A"]["net_groups"] >= 2
        and comparisons["C_vs_B"]["net_groups"] >= 2
        and c_n > arms_summary["D"]["both_world_pairs_int"]
        and c_n >= arms_summary["E"]["both_world_pairs_int"]
        and len(conv_rows) >= 1
    )

    return {
        "complete": len(missing) == 0 and duplicates == 0,
        "n_measured_rows": len(by_ac),
        "duplicates": duplicates,
        "bcd_prompt_token_match": {
            "B_mean": b_pt, "C_mean": c_pt, "D_mean": d_pt,
            "max_minus_min_pct": bcd_pct_diff, "within_10pct": bcd_pct_diff <= 10.0,
        },
        "arms": arms_summary,
        "cheap_baselines": {
            "majority_pairs": "0/12",
            "cheap_rule_pairs": f"{sum(rule_pvec)}/12",
            "cheap_rule_rows": f"{rule_row_ok}/24",
        },
        "paired_comparisons": comparisons,
        "conversions_and_regressions": {
            "row_A_wrong_E_right": a_wrong_e_right_rows,
            "row_A_wrong_E_right_C_right": conv_rows,
            "row_conversion_rate": f"{len(conv_rows)}/{len(a_wrong_e_right_rows)}" if a_wrong_e_right_rows else "not estimable (empty subset)",
            "row_regressions_A_right_C_wrong": reg_rows,
            "pair_A_wrong_E_right": a_wrong_e_right_pairs,
            "pair_A_wrong_E_right_C_right": conv_pairs,
            "pair_conversion_rate": f"{len(conv_pairs)}/{len(a_wrong_e_right_pairs)}" if a_wrong_e_right_pairs else "not estimable (empty subset)",
            "pair_regressions_A_right_C_wrong": reg_pairs,
        },
        "verdict_promising_gate": promising,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--keys", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    raw_rows = [json.loads(l) for l in args.raw.read_text().splitlines() if l.strip()]
    keys = json.loads(args.keys.read_text())
    metrics = score_b3(raw_rows, keys, require_complete=True)
    txt = json.dumps(metrics, indent=2)
    if args.out:
        args.out.write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
