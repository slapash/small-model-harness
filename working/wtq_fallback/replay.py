"""Offline replay for sanitized WikiTableQuestions cap-triggered fallback and uncapped retry."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_jsonl(name):
    return [json.loads(line) for line in (ROOT / name).read_text(encoding="utf-8").splitlines() if line.strip()]


def replay():
    rows = load_jsonl("wtq_200_scores.jsonl")
    assert len(rows) == 200
    think_ok = sum(r["think2048_correct"] for r in rows)
    prefill_ok = sum(r["prefill24_correct"] for r in rows)
    capped = [r for r in rows if r["think2048_capped"]]
    assert all(not r["think2048_correct"] for r in capped), "expected all capped items wrong"
    empty_capped = sum(r["think2048_empty_pred"] for r in capped)

    fallback_ok = sum(r["prefill24_correct"] if r["think2048_capped"] else r["think2048_correct"] for r in rows)
    fixes = sum(r["prefill24_correct"] and not r["think2048_correct"] for r in capped)
    regressions = sum(not r["prefill24_correct"] and r["think2048_correct"] for r in capped)
    base_tokens = sum(r["think2048_tokens"] for r in rows)
    extra_tokens = sum(r["prefill24_tokens"] for r in capped)

    uncapped = load_jsonl("wtq_uncapped_scores.jsonl")
    assert len(uncapped) == 20
    unc_ok = sum(r["uncapped_correct"] for r in uncapped)
    unc_over_2048 = sum(r["uncapped_correct"] and r["completion_tokens"] > 2048 for r in uncapped)
    unc_still_capped = sum(r["finish_reason"] == "length" for r in uncapped)

    return {
        "n_items": len(rows),
        "think2048_correct": think_ok,
        "prefill24_correct": prefill_ok,
        "capped_count": len(capped),
        "capped_empty_pred": empty_capped,
        "cap_fallback_correct": fallback_ok,
        "fixes": fixes,
        "regressions": regressions,
        "base_tokens": base_tokens,
        "extra_tokens": extra_tokens,
        "extra_token_pct": round(100.0 * extra_tokens / base_tokens, 2),
        "uncapped_selected_n": len(uncapped),
        "uncapped_selected_correct": unc_ok,
        "uncapped_solved_over_2048": unc_over_2048,
        "uncapped_still_capped": unc_still_capped,
    }


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2, sort_keys=True))
