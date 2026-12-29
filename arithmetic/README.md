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

## Did chat formatting cause the failure?

Two follow-ups reused the same questions, donors, model file, seed, greedy decoding and 160-token limit. Rather than include the examples in one prompt, the first used a user/assistant exchange for each example. The second kept those exchanges and applied a −100 logit bias to each of the two thinking-tag tokens on **all** arms, including the baseline. The original scorer rejected both follow-ups as replacements for review.

| Condition | Separate turns: correct / 24 | Pairs / 12 | Turns + tag bias: correct / 24 | Pairs / 12 |
|---|---:|---:|---:|---:|
| A · no examples | 13 | 4 | 14 | 5 |
| B · clean examples | 0 | 0 | 6 | 0 |
| C · repairs | 0 | 0 | 9 | 1 |
| D · shuffled repairs | 0 | 0 | 6 | 1 |
| E · review A | 13 | 5 | 13 | 5 |

**Fewer cutoffs did not mean more usable answers.** The original 66 length stops fell to 44 in each follow-up. With separate turns, none of the 72 example-conditioned outputs (B–D) passed the format check. All 48 that stopped normally contained a thinking tag. With tag bias, none of the 72 contained a tag and 21 passed the format check. This is an observation about the output contract, not proof about the model’s reasoning.

In the tag-bias run, C got two of the three answers that review rescued from A, but lost **eight** that A had right. C and shuffled D both solved just one complete pair. Counting recovered errors without regressions would give the wrong recommendation.

[Parsed answers](followups.csv) use `multi` for separate turns and `bias` for the added token bias. A number is the parsed answer, `limit` is a cutoff and `invalid` is a stopped answer that failed the parser. The repository verifier compares these values to [the original key](keys.json). The tag counts are a separate audit of the original outputs, not recoverable from this table. The saved rows retained the final user message rather than all rendered turns; the description of chat formatting comes from the runners. These are exploratory retests, not fresh evaluation sets.

## Original pilot: audit corrections

- Recounting `finish_reason` gives **66 length / 54 stop**, not the first report's 65 length stops. Of 120 measured outputs, 47 passed the format check and only one of those was wrong. A missing answer is scored as a failure. This mainly measures completion within budget; it cannot establish how often a longer generation would solve the math.
- Contrary to the original protocol, the examples and tasks share numerals. The [independent verifier](verify.py) enumerates the overlap. The archived scorer uses 5,000 bootstrap resamples rather than the planned 10,000. Treat the pilot descriptively.
- Longer budgets and terser demonstrations have **not** been evaluated here. The observed data are no longer a blind test.

Run `python3 -B verify.py` in this directory for the standard-library recount of the original pilot. It checks the available frozen file hashes, reconstructs answers and compares saved outcomes. The historical live runner is omitted. The original [scorer](score.py) and its unit tests additionally use NumPy; they are not needed for the recount.

[Protocol](PROTOCOL.md) · [Manifest](manifest.json) · [Donors](donors.json) · [Questions](questions.json) · [Answers](keys.json) · [Raw calls](raw.jsonl) · [Original metrics](metrics.json)
