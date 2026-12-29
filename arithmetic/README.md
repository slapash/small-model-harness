# Arithmetic: did worked corrections save a second turn?

**No improvement under this budget.** We used 12 pairs of related questions with changed facts, greedy LFM3-1.7B decoding, reasoning mode off and a 160-token output limit. Each row below scores the same 24 questions. A pair passes only if both answers are correct. Three smoke calls are excluded.

| Condition | Correct /24 | Pairs /12 | Valid /24 | Length stops | Total tokens charged to condition |
|---|---:|---:|---:|---:|---:|
| A · no examples | 13 | 4 | 14 | 9 | 4,965 |
| B · four clean examples | 9 | 2 | 9 | 13 | 14,629 |
| C · three repairs and one clean example | 7 | 1 | 7 | 16 | 14,766 |
| D · shuffled repairs | 4 | 0 | 4 | 17 | 14,913 |
| E · review the answer from A | 13 | 5 | 13 | 11 | 13,467 |

E reuses A, not a fresh independent attempt. Its cost includes the first turn. It fixed four answers and broke four; C recovered none of the four review fixes. For example, on `P01_w0` A ran out of tokens and E returned the correct final 7. Compare `P09_w0` where review lost a correct answer. No arm passed the criterion for replacing review with repair examples.

## Audit corrections

- Recounting `finish_reason` gives **66 length / 54 stop**, not the first report's 65 length stops. Of 120 measured outputs, 47 passed the format check and only one of those was wrong. A missing answer is scored as a failure. This mainly measures completion within budget; it cannot establish how often a longer generation would solve the math.
- Contrary to the original protocol, the examples and tasks share numerals. The [independent verifier](verify.py) enumerates the overlap. The archived scorer uses 5,000 bootstrap resamples rather than the planned 10,000. Treat the pilot descriptively.
- Longer budgets and terser demonstrations have **not** been evaluated here. The observed data are no longer a blind test.

Run `python3 -B verify.py` in this directory for the standard-library recount. It checks the available frozen file hashes, reconstructs answers and compares saved outcomes. The historical live runner is omitted. The original [scorer](score.py) and its unit tests additionally use NumPy; they are not needed for the recount.

[Protocol](PROTOCOL.md) · [Manifest](manifest.json) · [Donors](donors.json) · [Questions](questions.json) · [Answers](keys.json) · [Raw calls](raw.jsonl) · [Original metrics](metrics.json)
