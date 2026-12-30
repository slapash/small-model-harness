# Decoding-Budget Recovery on Table QA (WTQ)

A practical, zero-training improvement found in saved `LFM3-1.7B` WikiTableQuestions outputs: **only trigger a 24-token short-answer fallback when long-form thinking hits its generation cap.**

## Findings (replayed from sanitized score records)

- **Long thinking (`think2048`, cap 2,048 tokens):** `115/200` (57.5%), `272,307` generated tokens. All `76/200` items that hit the 2,048-token cap were wrong (`72` had empty extracted predictions).
- **Short assistant-prefill (`prefill24`, 24 tokens):** `72/200` (36.0%). Replacing long thinking outright breaks far more than it fixes.
- **Cap-triggered fallback (`think2048` → `prefill24` only on cap hit):** **`126/200` (63.0%)** — **`11` fixes, `0` regressions**, adding `1,824` generated tokens (`+0.67%`).
- **Uncapped retry on 20 selected capped failures (`wtq_uncapped_scores.jsonl`):** **`13/20`** recovered (`7` solved past 2,048 tokens, `6` below 2,048; `4` still hit the 8,192 cap, `3` finished wrong).

## Caveats and next step

- The `115 → 126/200` fallback is a **post-hoc offline combination** of saved runs; prompt prefill latency of the second call is not measured here. Validate on untouched questions with end-to-end wall time before deploying.
- The `13/20` retry was run on a **selected** subset of previously capped items under changed inference settings; do not extrapolate `13/20` to all failures.
- No WikiTableQuestions corpus text, tables, or gold answers are redistributed—only sanitized per-item score/token metadata.

## Replay offline

```sh
python3 -B working/wtq_fallback/replay.py
```
