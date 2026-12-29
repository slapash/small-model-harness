"""B4 0B: Strict final-segment scorer, frozen disclosure-time matcher, and whole-world paired bootstrap.

Failure categories (never collapsed):
- correct: valid single unambiguous ANSWER: <CODE> matching gold after </think> and normal EOS
- wrong: valid single unambiguous ANSWER: <CODE> in allowed_choices, != gold
- truncated: finish_reason != "stop" (hit max_new_tokens ceiling)
- unclosed_think: thinking enabled, but no </think> boundary before termination
- missing: final segment after </think> has no ANSWER: line
- duplicated: final segment has >1 ANSWER: line
- malformed: ANSWER: line has non-allowed code or trailing prose
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

FAILURE_CATEGORIES = (
    "correct",
    "wrong",
    "truncated",
    "unclosed_think",
    "missing",
    "duplicated",
    "malformed",
)

ANSWER_LINE_RE = re.compile(r"^\s*ANSWER:\s*([A-Za-z0-9_]+)\s*$")


@dataclass(frozen=True)
class ScoreResult:
    category: str
    parsed_choice: str | None
    correct: bool
    thinking_closed: bool
    final_segment: str


def score_generation(
    raw_text: str,
    finish_reason: str,
    allowed_choices: Sequence[str],
    gold_choice: str | None = None,
    require_think_close: bool = True,
) -> ScoreResult:
    """Score using the frozen final-segment convention.

    For a normal stop, thinking_closed means the boundary requirement passed
    (also true when disabled). Without gold_choice, the category 'correct'
    means valid syntax only; the correctness flag stays false.
    """
    if finish_reason != "stop":
        return ScoreResult("truncated", None, False, "</think>" in raw_text, "")

    if require_think_close:
        if "</think>" not in raw_text:
            return ScoreResult("unclosed_think", None, False, False, "")
        final_seg = raw_text.split("</think>", 1)[1].strip()
    else:
        final_seg = raw_text.strip()

    if not final_seg:
        return ScoreResult("missing", None, False, True, final_seg)

    lines = [ln.strip() for ln in final_seg.splitlines() if ln.strip()]
    answer_lines = [
        ln for ln in lines if re.match(r"^\s*ANSWER\s*:", ln, re.IGNORECASE)
    ]
    if len(answer_lines) == 0:
        return ScoreResult("missing", None, False, True, final_seg)
    if len(answer_lines) > 1:
        return ScoreResult("duplicated", None, False, True, final_seg)

    # Require the ANSWER: line to be the final non-empty line (no trailing prose)
    if lines[-1] != answer_lines[0]:
        return ScoreResult("malformed", None, False, True, final_seg)

    m = ANSWER_LINE_RE.match(answer_lines[0])
    if not m:
        return ScoreResult("malformed", None, False, True, final_seg)

    code = m.group(1).strip().upper()
    allowed_upper = {c.upper() for c in allowed_choices}
    if code not in allowed_upper:
        return ScoreResult("malformed", code, False, True, final_seg)

    if gold_choice is None:
        return ScoreResult("correct", code, False, True, final_seg)

    is_correct = code == gold_choice.upper()
    return ScoreResult(
        "correct" if is_correct else "wrong", code, is_correct, True, final_seg
    )


def find_disclosure_step(
    gen_token_texts: Sequence[str],
    target_strings: Sequence[str],
) -> int | None:
    """Frozen conservative disclosure matcher: return 1-based token index t where any target string
    first appears in the cumulative generated text (word-boundary matched for short codes), or None."""
    cumulative = ""
    patterns = []
    for s in target_strings:
        if not s:
            continue
        if len(s) <= 2:
            # Avoid false positives like letter 'M' inside 'minimum'; match standalone code or ANSWER: M
            patterns.append(
                re.compile(rf"(?<![A-Za-z0-9_]){re.escape(s)}(?![A-Za-z0-9_])")
            )
        else:
            patterns.append(re.compile(re.escape(s), re.IGNORECASE))

    for t_idx, piece in enumerate(gen_token_texts, start=1):
        cumulative += piece
        for pat in patterns:
            if pat.search(cumulative):
                return t_idx
    return None


def any_public_alias_disclosed(
    gen_token_texts: Sequence[str],
    public_aliases: Sequence[str],
    at_step: int,
) -> bool:
    """Blind E2 eligibility check: did the prefix up to `at_step` leave thinking or mention ANY public alias?"""
    prefix_text = "".join(gen_token_texts[:at_step])
    if "</think>" in prefix_text:
        return True
    disc = find_disclosure_step(gen_token_texts[:at_step], public_aliases)
    return disc is not None


def paired_world_bootstrap(
    world_vals_a: Sequence[float],
    world_vals_b: Sequence[float],
    replicates: int = 10000,
    seed: int = 1701,
) -> dict[str, float]:
    """Paired percentile 95% bootstrap over whole worlds (10,000 replicates, fixed seed 1701)."""
    a = np.asarray(world_vals_a, dtype=np.float64)
    b = np.asarray(world_vals_b, dtype=np.float64)
    assert len(a) == len(b) and len(a) > 0, "Aligned non-empty world arrays required"
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(replicates, len(diff)))
    boot = diff[idx].mean(axis=1)
    return {
        "n_worlds": int(len(diff)),
        "mean_a": round(float(a.mean()), 6),
        "mean_b": round(float(b.mean()), 6),
        "delta": round(float(diff.mean()), 6),
        "ci95_lo": round(float(np.quantile(boot, 0.025)), 6),
        "ci95_hi": round(float(np.quantile(boot, 0.975)), 6),
    }
