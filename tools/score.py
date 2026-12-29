"""Standalone offline scorer for B3-T (stdlib only).

Usage:
  python3 score.py --inputs data/public_inputs.jsonl --gold data/gold.jsonl \
      --raw out/raw.jsonl --predictor C --out out/score_C.json [--expected-pairs 24]

Rejects incomplete / duplicate / malformed input as a complete score. Does not use any
inference, network, or evaluator-only data beyond the supplied gold file.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from public import validate_action  # frozen public validator

NON_CALLS = ("WAIT", "CLARIFY", "NO_CALL")


class ScoringError(Exception):
    pass


def _reject(msg):
    raise ScoringError(msg)


def read_jsonl(path):
    p = Path(path)
    if not p.exists():
        _reject(f"missing file: {p}")
    rows = []
    text = p.read_text(encoding="utf-8")
    if text and not text.endswith("\n"):
        # Final newline not mandatory, but keep strict JSONL line handling.
        pass
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            _reject(f"{p}:{lineno}: blank line in JSONL")
        try:
            row = json.loads(line)
        except Exception as exc:
            _reject(f"{p}:{lineno}: malformed JSON: {exc}")
        if not isinstance(row, dict):
            _reject(f"{p}:{lineno}: record is not a JSON object")
        rows.append((lineno, row))
    return rows


def load_inputs_gold(inputs_path, gold_path, expected_pairs=None):
    inp_rows = read_jsonl(inputs_path)
    if not inp_rows:
        _reject("empty inputs file")
    inputs = {}
    for lineno, row in inp_rows:
        token = row.get("case_token")
        state = row.get("public_state")
        if not isinstance(token, str) or not token:
            _reject(f"{inputs_path}:{lineno}: missing/invalid case_token")
        if token in inputs:
            _reject(f"{inputs_path}:{lineno}: duplicate case_token {token}")
        if not isinstance(state, dict):
            _reject(f"{inputs_path}:{lineno}: missing/invalid public_state")
        if set(state.keys()) != {"request", "catalog", "events"}:
            _reject(f"{inputs_path}:{lineno}: public_state must contain exactly request/catalog/events")
        if set(row.keys()) != {"case_token", "public_state"}:
            _reject(f"{inputs_path}:{lineno}: public input row has extra/unknown keys")
        inputs[token] = state

    gold_rows = read_jsonl(gold_path)
    if not gold_rows:
        _reject("empty gold file")
    gold_by_token = {}
    pairs = defaultdict(dict)
    for lineno, row in gold_rows:
        token = row.get("case_token")
        if not isinstance(token, str) or not token:
            _reject(f"{gold_path}:{lineno}: missing/invalid case_token")
        if token in gold_by_token:
            _reject(f"{gold_path}:{lineno}: duplicate gold case_token")
        if token not in inputs:
            _reject(f"{gold_path}:{lineno}: gold token not in inputs: {token}")
        if row.get("split") != "eval":
            _reject(f"{gold_path}:{lineno}: gold split must be 'eval'")
        pair_id = row.get("pair_id")
        world = row.get("world")
        if not isinstance(pair_id, str) or not pair_id:
            _reject(f"{gold_path}:{lineno}: missing pair_id")
        if world not in ("A", "B"):
            _reject(f"{gold_path}:{lineno}: world must be A or B")
        if world in pairs[pair_id]:
            _reject(f"{gold_path}:{lineno}: duplicate world {world} in pair {pair_id}")
        if not isinstance(row.get("family"), str) or not row.get("family"):
            _reject(f"{gold_path}:{lineno}: missing family")
        gold = row.get("gold")
        if not isinstance(gold, dict) or gold.get("kind") not in ("call",) + NON_CALLS:
            _reject(f"{gold_path}:{lineno}: malformed gold action")
        gold_by_token[token] = row
        pairs[pair_id][world] = token

    missing_gold = set(inputs) - set(gold_by_token)
    extra_gold = set(gold_by_token) - set(inputs)
    if missing_gold or extra_gold:
        _reject(f"gold/input token mismatch: missing_gold={len(missing_gold)} extra_gold={len(extra_gold)}")
    for pair_id, worlds in sorted(pairs.items()):
        if set(worlds.keys()) != {"A", "B"}:
            _reject(f"pair {pair_id} incomplete worlds: {sorted(worlds.keys())}")
    if expected_pairs is not None and len(pairs) != expected_pairs:
        _reject(f"expected_pairs={expected_pairs} but found {len(pairs)} complete pairs")
    if len(inputs) != 2 * len(pairs):
        _reject("paired input integrity failure")
    return inputs, gold_by_token, pairs


def load_raw(raw_path, inputs):
    raw_rows = read_jsonl(raw_path)
    if not raw_rows:
        _reject("empty raw predictions file")
    by_predictor = defaultdict(dict)
    all_seen = set()
    for lineno, row in raw_rows:
        if "predictor" not in row or not isinstance(row["predictor"], str) or not row["predictor"]:
            _reject(f"{raw_path}:{lineno}: missing/invalid predictor")
        token = row.get("case_token")
        if not isinstance(token, str) or not token:
            _reject(f"{raw_path}:{lineno}: missing/invalid case_token")
        if token not in inputs:
            _reject(f"{raw_path}:{lineno}: unknown case_token {token}")
        pred = row["predictor"]
        key = (pred, token)
        if key in all_seen:
            _reject(f"{raw_path}:{lineno}: duplicate prediction for predictor={pred} case_token={token}")
        all_seen.add(key)
        if "first_response" not in row:
            _reject(f"{raw_path}:{lineno}: missing first_response")
        if "revision_triggered" not in row or not isinstance(row["revision_triggered"], bool):
            _reject(f"{raw_path}:{lineno}: missing/invalid revision_triggered")
        if row["revision_triggered"] and "revised_response" not in row:
            _reject(f"{raw_path}:{lineno}: missing revised_response when revision_triggered=true")
        by_predictor[pred][token] = row
    return by_predictor


def _canonical_equal(action, gold):
    if not isinstance(action, dict):
        return False
    if action.get("kind") != gold.get("kind"):
        return False
    if action.get("kind") == "call":
        if set(action.keys()) != {"kind", "tool", "args"}:
            return False
        return action.get("tool") == gold.get("tool") and action.get("args") == gold.get("args")
    return set(action.keys()) == {"kind"}


def _basic_syntax(action):
    if not isinstance(action, dict):
        return False, None
    kind = action.get("kind")
    if kind in NON_CALLS:
        return True, kind
    if kind == "call":
        ok = (
            set(action.keys()) == {"kind", "tool", "args"}
            and isinstance(action.get("tool"), str)
            and isinstance(action.get("args"), list)
        )
        return ok, kind
    return False, kind


def _tool_role_map(state, tool_name):
    for t in state["catalog"].get("tools", []):
        if t.get("name") == tool_name:
            return {p.get("role"): i for i, p in enumerate(t.get("params", []))}
    return {}


def classify(state, gold, action):
    val = validate_action(state, action)
    syntax_ok, kind = _basic_syntax(action)
    schema_valid = bool(val["schema_valid"])
    state_valid = bool(val["state_valid"])
    valid = bool(val["valid"])
    exact = valid and _canonical_equal(action, gold)
    abstention = valid and kind in NON_CALLS
    accepted_call = valid and kind == "call"
    legal_but_wrong = valid and not exact
    gold_kind = gold.get("kind")
    spurious_call = bool(accepted_call and gold_kind in ("NO_CALL", "CLARIFY"))
    wrong_tool = False
    wrong_handle = False
    wrong_direction = False
    if accepted_call and gold_kind == "call":
        if action.get("tool") != gold.get("tool"):
            wrong_tool = True
        else:
            roles = _tool_role_map(state, action.get("tool"))
            for role in ("record_id", "limit_id"):
                if role in roles:
                    ai = roles[role]
                    gi = roles.get(role)
                    av = action["args"][ai] if ai < len(action["args"]) else None
                    gv = gold["args"][gi] if gi is not None and gi < len(gold["args"]) else None
                    if av != gv:
                        wrong_handle = True
            if "direction" in roles:
                ai = roles["direction"]
                gi = roles.get("direction")
                av = action["args"][ai] if ai < len(action["args"]) else None
                gv = gold["args"][gi] if gi is not None and gi < len(gold["args"]) else None
                if av != gv:
                    wrong_direction = True
    elif accepted_call and gold_kind != "call":
        wrong_tool = action.get("tool") != (gold.get("tool") if gold_kind == "call" else None)
    return {
        "syntax_valid": syntax_ok,
        "schema_valid": schema_valid,
        "state_valid": state_valid,
        "valid": valid,
        "exact": exact,
        "abstention": abstention,
        "accepted_call": accepted_call,
        "legal_but_wrong": legal_but_wrong,
        "spurious_call_on_no_call_or_clarify": spurious_call,
        "wrong_tool": wrong_tool,
        "wrong_handle": wrong_handle,
        "wrong_direction": wrong_direction,
        "predicted_kind": kind,
        "gold_kind": gold_kind,
        "syntax_invalid": not syntax_ok,
        "schema_invalid": syntax_ok and not schema_valid,
        "state_invalid": schema_valid and not state_valid,
        "invalid": not valid,
        "schema_reasons": val.get("schema_reasons", []),
        "state_reasons": val.get("state_reasons", []),
    }


def _rate(num, den):
    return (num / den) if den else None


def _first_metrics(cls_rows):
    n = len(cls_rows)
    exact = sum(1 for c in cls_rows if c["exact"])
    valid = sum(1 for c in cls_rows if c["valid"])
    lbw = sum(1 for c in cls_rows if c["legal_but_wrong"])
    return {
        "rows": n,
        "exact_rows": exact,
        "exact_accuracy": _rate(exact, n),
        "accepted_rows": valid,
        "decision_coverage": _rate(valid, n),
        "legal_but_wrong_rows": lbw,
        "false_accept_rate_among_accepted": _rate(lbw, valid),
        "abstention_rows": sum(1 for c in cls_rows if c["abstention"]),
        "valid_abstention_coverage": _rate(sum(1 for c in cls_rows if c["abstention"]), n),
        "invalid_rows": sum(1 for c in cls_rows if c["invalid"]),
        "invalid_rate": _rate(sum(1 for c in cls_rows if c["invalid"]), n),
        "syntax_invalid_rows": sum(1 for c in cls_rows if c["syntax_invalid"]),
        "schema_invalid_rows": sum(1 for c in cls_rows if c["schema_invalid"]),
        "state_invalid_rows": sum(1 for c in cls_rows if c["state_invalid"]),
        "spurious_calls_on_no_call_or_clarify": sum(
            1 for c in cls_rows if c["spurious_call_on_no_call_or_clarify"]
        ),
        "wrong_tool_rows": sum(1 for c in cls_rows if c["wrong_tool"]),
        "wrong_handle_rows": sum(1 for c in cls_rows if c["wrong_handle"]),
        "wrong_direction_rows": sum(1 for c in cls_rows if c["wrong_direction"]),
    }


def _family_breakdown(gold_by_token, pairs, row_results):
    fams = defaultdict(lambda: {"rows": 0, "pairs": set(), "first_exact": 0, "final_exact": 0,
                                "first_legal_but_wrong": 0, "first_spurious": 0,
                                "final_legal_but_wrong": 0})
    row_by_token = {r["case_token"]: r for r in row_results}
    for token, g in gold_by_token.items():
        fam = g["family"]
        f = fams[fam]
        f["rows"] += 1
        f["pairs"].add(g["pair_id"])
        r = row_by_token[token]
        f["first_exact"] += int(r["first_exact"])
        f["final_exact"] += int(r["final_exact"])
        f["first_legal_but_wrong"] += int(r["first_legal_but_wrong"])
        f["first_spurious"] += int(r["first_spurious_call"])
        f["final_legal_but_wrong"] += int(r["final_legal_but_wrong"])
    pair_both_first = defaultdict(int)
    pair_both_final = defaultdict(int)
    for pair_id, worlds in pairs.items():
        fam = gold_by_token[worlds["A"]]["family"]
        ra = row_by_token[worlds["A"]]
        rb = row_by_token[worlds["B"]]
        if ra["first_exact"] and rb["first_exact"]:
            pair_both_first[fam] += 1
        if ra["final_exact"] and rb["final_exact"]:
            pair_both_final[fam] += 1
    out = {}
    for fam, f in sorted(fams.items()):
        out[fam] = {
            "rows": f["rows"],
            "pairs": len(f["pairs"]),
            "pair_first_both_correct": pair_both_first[fam],
            "pair_final_both_correct": pair_both_final[fam],
            "row_first_exact": f["first_exact"],
            "row_final_exact": f["final_exact"],
            "first_legal_but_wrong": f["first_legal_but_wrong"],
            "final_legal_but_wrong": f["final_legal_but_wrong"],
            "first_spurious_calls": f["first_spurious"],
        }
    return out


def score_predictor(inputs, gold_by_token, pairs, raw_rows_for_predictor, predictor):
    expected_tokens = set(inputs)
    got_tokens = set(raw_rows_for_predictor)
    missing = expected_tokens - got_tokens
    extra = got_tokens - expected_tokens
    if missing:
        _reject(f"incomplete predictions for predictor={predictor}: missing {len(missing)} of {len(expected_tokens)} rows")
    if extra:
        _reject(f"unknown prediction tokens for predictor={predictor}: {len(extra)} extra rows")

    row_results = []
    row_by_token = {}
    for token in sorted(inputs):
        rec = raw_rows_for_predictor[token]
        state = inputs[token]
        gold = gold_by_token[token]["gold"]
        first = rec["first_response"]
        first_cls = classify(state, gold, first)
        triggered = bool(rec["revision_triggered"])
        revised_cls = None
        if triggered:
            revised_cls = classify(state, gold, rec.get("revised_response"))
            final_cls = revised_cls
            revised_attempted = True
        else:
            final_cls = first_cls
            revised_attempted = False
        row = {
            "case_token": token,
            "pair_id": gold_by_token[token]["pair_id"],
            "world": gold_by_token[token]["world"],
            "family": gold_by_token[token]["family"],
            "gold_kind": first_cls["gold_kind"],
            "first_kind": first_cls["predicted_kind"],
            "first_valid": first_cls["valid"],
            "first_exact": first_cls["exact"],
            "first_legal_but_wrong": first_cls["legal_but_wrong"],
            "first_spurious_call": first_cls["spurious_call_on_no_call_or_clarify"],
            "first_wrong_handle": first_cls["wrong_handle"],
            "first_syntax_invalid": first_cls["syntax_invalid"],
            "first_schema_invalid": first_cls["schema_invalid"],
            "first_state_invalid": first_cls["state_invalid"],
            "first_abstention": first_cls["abstention"],
            "first_invalid": first_cls["invalid"],
            "first_schema_reasons": first_cls["schema_reasons"],
            "first_state_reasons": first_cls["state_reasons"],
            "revision_triggered": triggered,
            "revised_valid": revised_cls["valid"] if revised_cls else None,
            "revised_exact": revised_cls["exact"] if revised_cls else None,
            "revised_legal_but_wrong": revised_cls["legal_but_wrong"] if revised_cls else None,
            "final_valid": final_cls["valid"],
            "final_exact": final_cls["exact"],
            "final_legal_but_wrong": final_cls["legal_but_wrong"],
            "final_spurious_call": final_cls["spurious_call_on_no_call_or_clarify"],
            "final_abstention": final_cls["abstention"],
            "final_invalid": final_cls["invalid"],
        }
        if "retrieval" in rec:
            row["retrieval"] = rec["retrieval"]
        row_results.append(row)
        row_by_token[token] = row

    first_cls_all = [c for c in (
        classify(inputs[t], gold_by_token[t]["gold"], raw_rows_for_predictor[t]["first_response"])
        for t in sorted(inputs)
    )]
    final_cls_all = []
    revised_cls_all = []
    for t in sorted(inputs):
        rec = raw_rows_for_predictor[t]
        gold = gold_by_token[t]["gold"]
        if rec["revision_triggered"]:
            rc = classify(inputs[t], gold, rec.get("revised_response"))
            revised_cls_all.append(rc)
            final_cls_all.append(rc)
        else:
            final_cls_all.append(classify(inputs[t], gold, rec["first_response"]))

    # Pairs and paired both-world correctness.
    pair_rows = []
    pair_first_both = 0
    pair_final_both = 0
    for pair_id in sorted(pairs):
        wa, wb = pairs[pair_id]["A"], pairs[pair_id]["B"]
        ra, rb = row_by_token[wa], row_by_token[wb]
        fboth = bool(ra["first_exact"] and rb["first_exact"])
        lboth = bool(ra["final_exact"] and rb["final_exact"])
        pair_first_both += int(fboth)
        pair_final_both += int(lboth)
        pair_rows.append({
            "pair_id": pair_id,
            "family": gold_by_token[wa]["family"],
            "world_A_token": wa,
            "world_B_token": wb,
            "first_exact_A": ra["first_exact"],
            "first_exact_B": rb["first_exact"],
            "first_both_correct": fboth,
            "final_exact_A": ra["final_exact"],
            "final_exact_B": rb["final_exact"],
            "final_both_correct": lboth,
            "first_legal_but_wrong_rows": int(ra["first_legal_but_wrong"]) + int(rb["first_legal_but_wrong"]),
            "final_legal_but_wrong_rows": int(ra["final_legal_but_wrong"]) + int(rb["final_legal_but_wrong"]),
        })

    n_rows = len(row_results)
    n_pairs = len(pair_rows)
    first_metrics = _first_metrics(first_cls_all)
    first_metrics["pair_both_correct"] = pair_first_both
    first_metrics["pair_both_correct_accuracy"] = _rate(pair_first_both, n_pairs)
    final_metrics = _first_metrics(final_cls_all)
    final_metrics["pair_both_correct"] = pair_final_both
    final_metrics["pair_both_correct_accuracy"] = _rate(pair_final_both, n_pairs)
    final_metrics["revision_triggered_rows"] = len(revised_cls_all)
    final_metrics["revision_rate"] = _rate(len(revised_cls_all), n_rows)
    revised_metrics = {
        "attempted_rows": len(revised_cls_all),
        "exact_rows": sum(1 for c in revised_cls_all if c["exact"]),
        "exact_accuracy_among_attempted": _rate(sum(1 for c in revised_cls_all if c["exact"]), len(revised_cls_all)),
        "valid_rows": sum(1 for c in revised_cls_all if c["valid"]),
        "valid_coverage_among_attempted": _rate(sum(1 for c in revised_cls_all if c["valid"]), len(revised_cls_all)),
        "legal_but_wrong_rows": sum(1 for c in revised_cls_all if c["legal_but_wrong"]),
        "invalid_rows": sum(1 for c in revised_cls_all if c["invalid"]),
        "syntax_invalid_rows": sum(1 for c in revised_cls_all if c["syntax_invalid"]),
        "schema_invalid_rows": sum(1 for c in revised_cls_all if c["schema_invalid"]),
        "state_invalid_rows": sum(1 for c in revised_cls_all if c["state_invalid"]),
        "abstention_rows": sum(1 for c in revised_cls_all if c["abstention"]),
    }

    gold_kind_counts = defaultdict(int)
    predicted_kind_counts = defaultdict(int)
    for t in sorted(inputs):
        gold_kind_counts[gold_by_token[t]["gold"]["kind"]] += 1
        pk = _basic_syntax(raw_rows_for_predictor[t]["first_response"])[1]
        predicted_kind_counts[str(pk)] += 1

    family = _family_breakdown(gold_by_token, pairs, row_results)
    metrics = {
        "complete": True,
        "scorer": "score.py",
        "predictor": predictor,
        "n_rows": n_rows,
        "n_pairs": n_pairs,
        "primary": {
            "pair_first_both_correct": pair_first_both,
            "pair_first_both_correct_accuracy": _rate(pair_first_both, n_pairs),
            "pair_final_both_correct": pair_final_both,
            "pair_final_both_correct_accuracy": _rate(pair_final_both, n_pairs),
        },
        "first": first_metrics,
        "revised": revised_metrics,
        "final": final_metrics,
        "gold_kind_counts": dict(sorted(gold_kind_counts.items())),
        "predicted_kind_counts_first": dict(sorted(predicted_kind_counts.items())),
        "family_breakdown": family,
        "pairs": pair_rows,
        "rows": row_results,
    }
    return metrics


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--predictor", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--expected-pairs", type=int, default=None)
    args = ap.parse_args(argv)

    out_path = Path(args.out)
    try:
        inputs, gold_by_token, pairs = load_inputs_gold(args.inputs, args.gold, args.expected_pairs)
        by_predictor = load_raw(args.raw, inputs)
        if args.predictor is None:
            if len(by_predictor) != 1:
                _reject(f"--predictor required when raw has {len(by_predictor)} predictors")
            predictor = next(iter(by_predictor))
        else:
            predictor = args.predictor
            if predictor not in by_predictor:
                _reject(f"predictor {predictor!r} absent from raw")
        metrics = score_predictor(inputs, gold_by_token, pairs, by_predictor[predictor], predictor)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({
            "complete": True,
            "predictor": predictor,
            "n_rows": metrics["n_rows"],
            "n_pairs": metrics["n_pairs"],
            "pair_first_both_correct": metrics["primary"]["pair_first_both_correct"],
            "pair_final_both_correct": metrics["primary"]["pair_final_both_correct"],
            "out": str(out_path),
        }, sort_keys=True))
        return 0
    except ScoringError as exc:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"complete": False, "error": str(exc), "predictor": args.predictor}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"SCORE REJECTED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
