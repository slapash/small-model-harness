> Historical study. Only the aggregate audit records linked below are distributed. References to plans, runs and other files describe the original experiments, not dependencies of this release. See [the later controls](README.md) before interpreting these results.

# What can a small coprocessor do for frozen LFM3?

We separated two questions: **can a small module follow a relation the model misses, and can the model then use that result for an instruction the module never saw?** The first is a reader test. The second is a communication test. Success on one is not evidence for the other.

## Decision

**Keep the graph reader as a specialist. Do not make a question-conditioned cache the default.** On shuffled tables, a tiny recurrent module learned to follow links beyond the lengths it saw in training. It solved the traversal *outside* the frozen model. A four-way result could then cross into LFM3 through text, soft embeddings or appended keys and values. The important computation was in the reader, not in the size of the message.

| Decision | Evidence | What to use |
|---|---|---|
| Need an exact path in this known format? | The learned reader is strong, but a deterministic traversal is exact. | Use the deterministic result where the structure is available. |
| Need to send that result to LFM3? | On fresh 5–8-hop cases, learned messages got 512/512; a development-selected sentence got 505/512, and they tied with forced choices. | Try plain text first. Keep learned slots for a measured tight token budget. |
| Need automatic stopping? | A fixed retention threshold matched 16 reads on the long uppercase split, but still made confident errors in lowercase. | A useful local signal, not a general judge. |
| Need better science answers? | Neither the hidden-state confidence probe nor the question-specific cache cleared its gate. The latter scored below the fixed cache on ARC-Challenge. | Do not deploy this intervention or tune it further against these test questions. |

This is a proof of concept for a specialist and its communication channels, not a replication of a large latent-deliberation paper, a LoRA comparison, or a claim about all possible coprocessors. The external agent/tool harness was deliberately left out.

## How to read the evidence

- The base is [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B/tree/f72dfe953f534820b0cbbbff63b003fd2d43ced5), frozen in evaluation mode. No LoRA, tool router, agent, or chain-of-thought decoding. **Native** means the highest logit over all 128,000 tokens on the first generation step; any other token, including formatting, is wrong. **Forced** picks among the four legal tokens. Neither estimates the model's best performance given a longer thinking budget.
- Each graph has 20 shuffled edges and four disjoint paths to A–D. The reader gets the locations of the source and destination in each row and the query, not the depth, graph IDs or answer. It knows which positions go together. This is a strong structural prior. A dictionary traversal solves the grammar exactly and should be preferred if this is your actual application.
- A *pair* is one graph and a twin with two destinations exchanged. The answer changes, the depth and lexical counts do not. **Both** requires two correct answers, not merely changing the prediction. Intervals in percentage points are paired 95% bootstrap intervals over graph pairs, 4,000 draws, conditional on trained checkpoints and this generator. Seeds share the same test data. Intervals do not count repeated seeds as new graphs, account for every exploratory comparison, or measure task-to-task variability.
- The phases have different held-out sets. Compare arms **within** a phase, not raw numbers between phases. See the protocols for the test gates and README for replay and CPU-only audits.

## 1. Did repeated reads help, or did a classifier learn a shortcut?

We tapped the output of the fourth block once. A 2,048→64 projection operates on role-centered source, destination and query vectors. Each read attends to the closest source keys and updates the query from their corresponding destination values. A self-candidate at 0.45 can preserve an endpoint. A trained four-way classifier reads the final vector. The writer mixes four learned 2,048-dimensional residual directions and adds the result before the frozen final norm. It is intentionally **capable of forcing the letter**. It is not an independent solver.

Train: 4,096 pairs of depth 1–4; development: 256 pairs. Held out: 512 pairs at depth 1–4, 1,024 at depth 5–8, 512 at depth 5–8 with changed wording. Mean of seeds 17, 41 and 73. First four numeric columns: forced choice. Last column: unrestricted next token on the standard long split.

| Condition | 1–4 hops | 5–8 hops | Both twins 5–8 | 5–8 new wording | 5–8 native token |
| :--- | ---: | ---: | ---: | ---: | ---: |
| No intervention | 31.64% | 25.10% | 0.39% | 25.78% | 10.16% |
| Chat prompt, no intervention | 26.07% | 25.29% | 0.39% | 25.88% | 0.00% |
| Final representation probe | 43.13% | 25.72% | 3.29% | 25.03% | 25.70% |
| Trained for one read | 46.19% | 25.00% | 1.95% | 24.15% | 24.95% |
| Random projection, learned head | 84.57% | 70.21% | 53.84% | 49.97% | 70.26% |
| Cosine, learned head | 93.36% | 76.29% | 63.41% | 75.94% | 76.29% |
| Learned read ×8 + Δh | 99.97% | 99.87% | 99.74% | 97.46% | 99.87% |
| Twin’s state + Δh | 0.00% | 0.03% | 0.00% | 1.04% | 0.03% |
| Constant + Δh | 39.26% | 25.54% | 2.15% | 24.80% | 25.49% |
| Zero Δh | 31.64% | 25.10% | 0.39% | 25.78% | 10.16% |
| Correct label + Δh (oracle) | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |

On depth 5–8 the learned reader plus writer was correct on **2043, 2048, 2045 of 2,048** items respectively; both answers were correct on **1019, 1024, 1021 of 1,024 pairs**. The paired advantage was +99.35 pp [+98.86, +99.71] over no intervention, +97.79 pp [+97.17, +98.34] over a separately trained one-read model, +99.74 pp [+99.54, +99.90] over exchanging twin states, and +36.33 pp [+33.56, +39.16] over the fixed cosine reader with a trained head. Both prespecified gates passed. The reader's own class and the residual writer's forced answer never differed on this split. This isolates the gain in the reader, not in the final write.

**Same checkpoint, different number of reads.** This removes retraining as an explanation. Stopping at four reads is insufficient for paths of length five or more. Running longer than needed can also degrade performance.

| Reads | 1 | 2 | 4 | 8 | 16 | 32 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5–8 hops | 25.16% | 25.44% | 25.37% | 99.87% | 99.85% | 98.39% |
| Depth 5 | 25.85% | 25.78% | 26.11% | 99.93% | 99.80% | 98.18% |
| Depth 6 | 25.59% | 25.72% | 24.41% | 99.87% | 99.80% | 97.92% |
| Depth 7 | 24.28% | 23.50% | 25.33% | 99.93% | 99.93% | 98.57% |
| Depth 8 | 24.93% | 26.76% | 25.65% | 99.74% | 99.87% | 98.89% |

**What changed before the main run.** An uncentered smoke test failed even at depth one. Training it longer did not solve it. Centering separately by role using training features reduced the observed strongest competing similarity from 0.619 to 0.164, below the 0.45 self-candidate. The centered smoke passed. A reload discrepancy was traced to exact ties: vocabulary argmax orders by token ID, forced choice by option order. We compare like with like, not one scorer to the other. The independent reload test covered 96 smoke and 288 main predictions. See [phase 1 audit](artifacts/main/audit.json).

## 2. Can frozen LFM3 use the answer for an instruction the reader has not seen?

**Yes, on a one-token compositional readout.** Prefix: solve the graph and state the final letter. Send a message *before* the next instruction. Suffix: a freshly permuted letter-to-color lookup table, shared within a twin pair, then a request for the associated color. The reader never sees the suffix; it cannot know the requested color. LFM3 itself must use the message and the table. The model's weights, including its language head, stay frozen.

The seed-17 reader's four probabilities mix four learned messages of four embeddings each (32,768 trainable scalars). `hard` instead sends the argmax as text, e.g. ` A (final).` (four tokens); `native_hard` takes that letter from LFM3's own restricted A–D logits. `mean` sends a uniform mixture. `donor` swaps the two messages. The `teacher` controls supply the true endpoint; only training and explicitly marked diagnostic branches have that privilege. We trained just the messages on short-path tasks with known endpoints for 128 updates × 8, selecting step 128 by minimum development cross-entropy. Cached and full recomputation had identical logits on the eight-row parity check for all four checked branches.

| Interface | Short | 5–8 hops | Both twins, 5–8 | New colors | 5–8 forced |
| :--- | ---: | ---: | ---: | ---: | ---: |
| none | 0/256 | 0/512 | 0/256 | 0/256 | 125/512 |
| mean | 60/256 | 135/512 | 5/256 | 59/256 | 133/512 |
| donor | 0/256 | 0/512 | 0/256 | 0/256 | 0/512 |
| native_hard | 75/256 | 128/512 | 0/256 | 45/256 | 141/512 |
| hard | 242/256 | 474/512 | 219/256 | 170/256 | 507/512 |
| soft | 256/256 | 511/512 | 255/256 | 256/256 | 511/512 |
| v_soft | 254/256 | 375/512 | 148/256 | 187/256 | 376/512 |
| v_donor | 0/256 | 50/512 | 0/256 | 20/256 | 50/512 |
| teacher_hard | 242/256 | 475/512 | 220/256 | 170/256 | 508/512 |
| teacher_soft | 256/256 | 512/512 | 256/256 | 256/256 | 512/512 |

Except for the last column, scores use the actual next token across the entire vocabulary. The no-message run's zero is in part a formatting failure: restricted to the four colors, it got 125/512. The informative comparison is against the **same reader** speaking text. On the primary long split, soft minus that text on both-twins-correct was **+14.06 pp [+10.16, +18.36]**. This passes the threshold for this particular text template, not for arbitrary natural language. The first comparison also allows a soft mixture more information than the hard letter. See the stronger text control below.

Swapping the two messages made LFM3 answer with the other twin's color on 511/512, and its own on 0/512. Holding the message fixed and changing every codebook entry yielded the right answer under both maps on 511/512 (random derangement) and 511/512 (cyclic change). New color words also worked. This separates transmission from a fixed color bias.

**Where is the computation?** A prototype reader applied to actual layer-3 attention values (`v_soft`, with `v_donor` as the swap) was weaker. If you bypass LFM3 and apply the lookup table in Python, the main reader solves 511/512, the value reader 372/512 and an input-embedding reader 512/512. Structured spans make symbol identity accessible *without contextual reasoning*. The result supports a communication channel, not the necessity of internal activations. [Phase 2 audit](artifacts/post/audit.json).
## 3. Appending actual keys and values works, but is not better here

For each endpoint we averaged the last four post-rotation key/value positions from the soft messages on 64 **training** prompts. This is the `fixed` bank: it is already informed by phase 2 training. We then optimized its 180,224 entries for a further 128 updates on the same short examples in the same order as phase 2. The phase 3 checkpoint selected at step 128 supplies `direct`. Its four entries are mixed by the reader probabilities before the codebook arrives. `mean` has no endpoint information. `prompt_kv` instead captures the current prompt's own soft-token K/V and appends only those. `v_direct` uses the alternative value reader. Only `teacher_direct` gets the true endpoint on test.

| Interface | Short | 5–8 hops | Both twins, 5–8 | New colors | 5–8 forced |
| :--- | ---: | ---: | ---: | ---: | ---: |
| none | 0/256 | 0/512 | 0/256 | 0/256 | 110/512 |
| mean | 58/256 | 126/512 | 4/256 | 74/256 | 125/512 |
| donor | 0/256 | 0/512 | 0/256 | 0/256 | 0/512 |
| hard | 239/256 | 473/512 | 218/256 | 154/256 | 507/512 |
| soft | 256/256 | 512/512 | 256/256 | 254/256 | 512/512 |
| direct | 256/256 | 512/512 | 256/256 | 254/256 | 512/512 |
| fixed | 256/256 | 511/512 | 255/256 | 254/256 | 511/512 |
| prompt_kv | 255/256 | 511/512 | 255/256 | 252/256 | 511/512 |
| v_direct | 245/256 | 379/512 | 153/256 | 199/256 | 379/512 |
| v_donor | 7/256 | 50/512 | 0/256 | 17/256 | 50/512 |
| teacher_direct | 256/256 | 512/512 | 256/256 | 256/256 | 512/512 |

With ground truth hidden, direct K/V passed the communication test. It followed the wrong twin on 512/512 swaps and solved both the original and a deranged codebook on 512/512 trials. On **both twins correct**, direct minus the original text format was +14.84 pp [+10.55, +19.53]; direct minus soft was +0.00 pp [+0.00, +0.00]. The latter is a ceiling tie on this sample, not proof of equivalence. **No preference for direct K/V.** The initialized bank already got 511/512; more optimization was not clearly necessary. This is a four-code channel, not a general cache processor.

**Cache integrity.** LFM3 mixes 6 global and 5 sliding attention blocks with 13 convolutions. We appended four attention slots in a private branch, leaving the original prefix intact and convolution states at their prefix values until the instruction arrived. The prompts fit the sliding window. In an eight-row development control, replaying the captured soft K/V *and* advanced convolution states reproduced all logits exactly. Omitting the convolution update changed a logit by as much as 13.046875, despite no argmax changes. These interfaces are not numerically interchangeable.

**Cost.** Across 512 long items on the T4, batch 8, summed prefill was 82.67 s, reader 0.260 s, and branch totals including the suffix were 29.43 s without a message, 34.82 s for text, 34.82 s for soft and 29.79 s for direct. These are instrumented batch totals with checks and separate block construction (0.034 s across alternatives), not interactive latency or a production speedup. [Phase 3 audit](artifacts/kv/audit.json).

## 4. When to stop following the graph — a useful, narrow controller

No retraining. At each step, stop if the reader assigns >0.90 probability to retaining the current state; cap at 16 transitions. The controller does not get the true depth. Each alphabet has 32 fresh twin pairs per depth, 1–16. Uppercase is the primary condition; lowercase changes intermediate symbols only. The table zooms in on the unseen 9–16 hop range. “Embedding” uses the same stopping idea with raw input-embedding similarities instead of the trained reader.

| Native correct, 9–16 hops | Frozen | 4 steps | 8 steps | 16 steps | 32 steps | Adaptive | Embedding |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| upper /512 | 47 | 131 | 124 | 511 | 508 | 511 | 203 |
| lower /512 | 83 | 135 | 132 | 479 | 438 | 484 | 304 |

Adaptive minus eight steps on **both twins correct**, primary native output: +96.48 pp [+94.14, +98.44]; versus 16: +0.00 pp [+0.00, +0.00]. The joint reader / forced / native thresholds passed. Mean checks across **all depths**: 9.45 upper, 9.59 lower. Premature-confidence risk: 0 upper and 21 lower rows stopped before the cap with a wrong read, each out of 1,024. Continuing blindly to 32 is not a fix. These are logical checks, not an end-to-end latency claim; batched evaluation also computes fixed-depth controls. This is evidence for **task-specific stopping**, not a general confidence detector.

Protocol · [Audit](artifacts/stop/audit.json) · Breakdown by depth

## 5. Can hidden states predict mistakes on real science questions? No reliable incremental gain

We used [AI2 ARC](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453) as a different task. Of 7,787 rows we retained 7,679 after filtering repeated normalized stems and requiring four distinct options. Numeric labels were mapped to A–D without reordering. Train 3,324, validation 858, test 1,151 Challenge and 2,346 Easy. Standardized logistic probes predict whether the frozen model's **four-way** prediction is right; they do not change the answer. The hidden vector comes from block 11 (zero-based), final prompt position. Telemetry uses option confidence, gap, entropy, option probability mass, native format validity, predicted letter and length. Hybrid uses both. Shuffled uses permuted training targets. Train only on pooled train; choose regularization by pooled validation log loss, choose the cheap comparator by validation accuracy at 80% acceptance. No test refit.

| ARC / predictor | At 80% coverage | Accuracy | At 50% | AUROC | Brier | NLL |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Challenge / pmax | 417/920 | 45.33% | 51.13% | 0.619 | 0.277 | 0.785 |
| Challenge / gap | 427/920 | 46.41% | 50.26% | 0.621 | 0.238 | 0.670 |
| Challenge / telemetry | 412/920 | 44.78% | 53.04% | 0.633 | 0.235 | 0.663 |
| Challenge / hidden | 401/920 | 43.59% | 45.22% | 0.550 | 0.246 | 0.685 |
| Challenge / hybrid | 415/920 | 45.11% | 52.35% | 0.630 | 0.235 | 0.663 |
| Challenge / shuffled | 413/920 | 44.89% | 49.57% | 0.598 | 0.245 | 0.683 |
| Easy / pmax | 1061/1876 | 56.56% | 63.94% | 0.682 | 0.244 | 0.697 |
| Easy / gap | 1054/1876 | 56.18% | 63.94% | 0.672 | 0.227 | 0.645 |
| Easy / telemetry | 1065/1876 | 56.77% | 65.13% | 0.693 | 0.221 | 0.631 |
| Easy / hidden | 1028/1876 | 54.80% | 59.51% | 0.609 | 0.242 | 0.676 |
| Easy / hybrid | 1058/1876 | 56.40% | 65.56% | 0.699 | 0.219 | 0.627 |
| Easy / shuffled | 1026/1876 | 54.69% | 61.04% | 0.632 | 0.246 | 0.685 |

At matched 80% coverage, Challenge hybrid minus selected telemetry: **+0.33 pp [-0.76, +1.41]**. They kept 858 of the same 920 questions. The required +2 pp with positive lower bound failed. We rerank inside each of 4,000 paired question resamples. The cheap scores are sufficient for this decision; no case for the extra hidden-state read here.

This is **not** an official model benchmark. We use one prompt and no chain-of-thought generation. With no option restriction the first token was a permitted letter on only 285/1,151 Challenge and 610/2,346 Easy rows (160 and 421 correct, respectively). Pretraining overlap is unknown. The same questions are used in §7, not a second independent replication.

Protocol · [Audit](artifacts/arc/audit.json) · Refit check

## 6. A stronger text baseline nearly erases the latent advantage

We compared 14 literal messages using **only** 64 dev rows and full-vocabulary target cross-entropy. We froze the selected templates before opening fresh test scores. `original` = ` X (final).`; `bare` = ` X`; `same` = ` The answer is X` (four tokens); `any` = ` X. The final letter is X.` (eight). X is the predicted endpoint. Index arms select a single bank entry with the argmax letter (just two bits), rather than interpolating entries. First three score columns are native correct counts.

| Message | Color /512 | New colors /256 | Objects /256 | Objects forced /256 |
| :--- | ---: | ---: | ---: | ---: |
| original | 482 | 172 | 0 | 26 |
| bare | 426 | 170 | 0 | 49 |
| same | 465 | 227 | 0 | 55 |
| any | 505 | 240 | 0 | 61 |
| soft | 512 | 255 | 8 | 83 |
| soft_index | 512 | 255 | 7 | 81 |
| direct | 512 | 255 | 10 | 80 |
| direct_index | 512 | 255 | 11 | 81 |

With simple repetition, the native both-twin advantage of soft slots over `any` is **+2.73 pp [+0.78, +5.08]**, positive but below the predeclared five-point requirement. When constrained to the four target words, the best dev-selected text and all four learned messages tie on the original and alternate colors (512/512 and 255/256). A substantial part of the original benefit was **getting the model to output an allowed token**. On the new inverse object instructions, even the strongest learned variant by native item count gets only 11/256, while looking up the reader’s chosen letter externally would yield 252/256. This motivates §8. The symbolic lookup is a diagnostic, not the score of a neural branch.

Protocol · [Audit](artifacts/text/audit.json) · Predictions summary

## 7. End-to-end cache intervention on ARC — do not promote

Unlike the four-letter message bank, this reader learns **from the question** using four-choice loss through the frozen tail. It appends four parallel key/value slots to the last global attention block (index 22) for the last prompt token. The 280,256-parameter dynamic arm competes with fixed learned slots, another question’s dynamic slots (donor), a trainable residual control and unmodified inference. `replay` recomputes the tail without intervention. We used the same ARC rows as §5, trained six epochs on train, picked the lowest pooled validation CE epoch per arm and seed, then scored untouched test rows for this comparison. Counts are for seeds 17, 41, 73 in order; means average scores, **not** ensemble votes. CE is four-way cross-entropy, lower is better.

| Variant | Challenge correct /1,151 | Mean | CE | Easy correct /2,346 | Mean | CE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| raw | 487 | 42.31% | 1.513 | 1207 | 51.45% | 1.238 |
| replay | 487 | 42.31% | 1.513 | 1206 | 51.41% | 1.238 |
| dynamic | 477, 476, 484 | 41.62% | 1.298 | 1251, 1275, 1278 | 54.05% | 1.113 |
| static | 494, 493, 495 | 42.92% | 1.298 | 1277, 1261, 1278 | 54.22% | 1.115 |
| donor | 485, 476, 484 | 41.85% | 1.308 | 1246, 1223, 1264 | 53.04% | 1.124 |
| residual | 497, 491, 501 | 43.12% | 1.288 | 1307, 1230, 1279 | 54.22% | 1.109 |

| Dynamic minus | Challenge (pp, 95% CI) | Easy (pp, 95% CI) |
| :--- | ---: | ---: |
| raw | -0.70 pp [-2.69, +1.27] | +2.60 pp [+1.45, +3.77] |
| replay | -0.70 pp [-2.69, +1.27] | +2.64 pp [+1.51, +3.79] |
| static | -1.30 pp [-2.35, -0.23] | -0.17 pp [-0.90, +0.57] |
| donor | -0.23 pp [-0.98, +0.52] | +1.01 pp [+0.47, +1.56] |
| residual | -1.51 pp [-3.19, +0.20] | -0.17 pp [-1.32, +1.02] |

For Challenge the minimum worthwhile effect was +2 pp over **both** raw and static, positive lower bounds and superiority to replay and donor. It failed. Versus raw, dynamic fixed 82, 86, 70 answers but broke 92, 97, 73 across the three runs. It changes decisions, not reliably for the better. Easy improved over raw but **did not beat fixed slots**. Question-specific latent computation has not earned its added complexity. The intervals resample questions paired across seeds, not seeds as independent data. No search over more injection sites on this test set.

Replay vs raw changed one option on 858 validation questions and one on 3,497 test questions. The separate 64-question inline check found zero dynamic flips and one residual flip relative to replayed interventions. This is numerical agreement at the decision level, not bitwise equivalence of two implementations.

Protocol · [Audit](artifacts/tail/audit.json) · Epoch selection

## 8. What broke the message? Change one factor at a time, in every combination

The largest average drop was **vocabulary**. Its excess drop over direction was +13.82 pp [+10.55, +17.29]. It cleared both thresholds.

**The correct letter was available. The failure came after the lookup.** With all five changes, direct KV gave the right first token just 17 times in 256 trials. Of the 197 first tokens outside the allowed set, 60 became correct when we restricted scoring to the four candidate words. This is not just an output-format problem. Restricting the choices shrank the vocabulary penalty to 27.61 percentage points, but reversing the mapping still cost 32.98 points. The vocabulary change also changes the category noun and article. These effects interact; adding the average drops would not predict a particular prompt's score.

The receiver got the same predicted letter, encoded three ways: the phase 6 validation-selected text, four soft embeddings, or four KV slots. We did not tune or retrain anything. Every one of 256 fresh graphs (5–8 steps, 128 twin pairs) saw all 32 combinations, for **24,576 continuations**. The reader plus exact Python mapping got **256/256**. The first **768** branches were repeated exactly after reload. These are repeated measurements, not thousands of independent graphs.

Bits left to right: **vocabulary** (colors → objects, including corresponding noun), **direction** (letter first → word first within each mapping), **delimiter** (equals → colon), **order** (sort by letter → sort by palette index), **frame** (instruction and answer stem). `00000` and `11111` reproduce the two endpoint formats from earlier rounds, on new data. The frame varies the entire wording, not one isolated phrase.

**Average drop** = accuracy at bit 0 minus accuracy at bit 1, averaging across the other 16 settings. Positive means the change hurts. 95% intervals resample whole pairs with the same 4,000 draws for all conditions. The predeclared descriptive rule for direct KV native accuracy requires at least a 10-point drop and at least a 5-point gap to second place, both with positive lower bounds. It is not multiplicity-corrected inference across arbitrary prompt families.

| Change (0 → 1) | Text native | Soft native | KV native | KV forced |
| :--- | ---: | ---: | ---: | ---: |
| Vocabulary | +48.39 pp [+46.61, +50.22] | +29.30 pp [+28.00, +30.69] | +46.97 pp [+44.82, +49.24] | +27.61 pp [+25.12, +30.18] |
| Direction | +1.71 pp [-0.12, +3.47] | +16.85 pp [+15.04, +18.60] | +33.15 pp [+31.62, +34.67] | +32.98 pp [+31.13, +34.81] |
| Delimiter | +3.08 pp [+2.29, +3.86] | -0.83 pp [-1.88, +0.17] | -0.93 pp [-2.17, +0.32] | -1.34 pp [-2.73, +0.12] |
| Order | -1.86 pp [-3.10, -0.61] | +13.28 pp [+11.69, +14.82] | +14.16 pp [+12.38, +15.92] | +12.43 pp [+10.42, +14.45] |
| Frame | +35.35 pp [+34.11, +36.57] | +41.60 pp [+40.14, +43.12] | +9.57 pp [+6.86, +12.35] | +5.54 pp [+3.22, +7.79] |

**Single changes at either end.** Correct answers out of 256, except the last column, which counts any legal next token, right or wrong. No cell was used to select a new template.

| Condition | Text native | Soft native | KV native | KV forced | KV in set |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 00000 | 252 | 256 | 256 | 256 | 256 |
| 10000 | 1 | 120 | 176 | 240 | 177 |
| 01000 | 195 | 177 | 219 | 220 | 256 |
| 00100 | 254 | 256 | 256 | 256 | 256 |
| 00010 | 250 | 224 | 253 | 253 | 256 |
| 00001 | 1 | 23 | 250 | 256 | 250 |
| 01111 | 33 | 28 | 175 | 186 | 225 |
| 10111 | 31 | 13 | 122 | 195 | 146 |
| 11011 | 0 | 0 | 11 | 65 | 46 |
| 11101 | 0 | 0 | 42 | 85 | 89 |
| 11110 | 0 | 0 | 18 | 103 | 26 |
| 11111 | 0 | 7 | 17 | 78 | 59 |

**Interactions.** First factor's drop with second bit 0 minus that same drop with second bit 1, averaging over the other three factors. A large interaction means the effect of a change depends on how the rest of the question is written.

| Interaction | KV native | KV forced |
| :--- | ---: | ---: |
| vocabulary × direction | -15.23 pp [-18.85, -11.38] | -18.70 pp [-22.61, -14.55] |
| order × frame | +12.79 pp [+9.62, +15.82] | +12.65 pp [+9.86, +15.58] |
| direction × frame | +7.62 pp [+4.49, +10.69] | +1.61 pp [-1.95, +5.13] |
| vocabulary × delimiter | +6.45 pp [+4.39, +8.45] | +7.57 pp [+5.08, +10.11] |
| vocabulary × order | -4.98 pp [-8.59, -1.37] | -0.63 pp [-4.25, +2.83] |
| vocabulary × frame | -3.22 pp [-6.89, +0.63] | -9.91 pp [-13.57, -6.15] |
| delimiter × frame | +2.93 pp [+0.98, +4.93] | -0.63 pp [-3.17, +1.86] |
| direction × delimiter | -2.83 pp [-5.18, -0.58] | -1.03 pp [-3.47, +1.37] |
| direction × order | +1.95 pp [-0.83, +4.83] | -0.24 pp [-3.61, +3.22] |
| delimiter × order | +1.56 pp [-0.24, +3.47] | +7.86 pp [+5.52, +10.35] |

**Error inspection, after scoring.** Strings are decoded single tokens with spaces preserved. Outside → correct counts cases in which restricting the vocabulary alone recovers the answer. This does not tell us what a longer generation would have said.

| Form, method | Correct | Wrong in set | Outside | Outside → correct if forced | Top outside strings |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 00000 Text | 252 | 0 | 4 | 4 | `" C"` × 4 |
| 00000 Soft slots | 256 | 0 | 0 | 0 | — |
| 00000 Direct KV | 256 | 0 | 0 | 0 | — |
| 11111 Text | 0 | 0 | 256 | 63 | `" B"` × 83, `" C"` × 63, `" A"` × 57 |
| 11111 Soft slots | 7 | 12 | 237 | 69 | `":\n"` × 73, `":"` × 61, `" not"` × 44 |
| 11111 Direct KV | 17 | 42 | 197 | 60 | `" the"` × 58, `" C"` × 41, `" D"` × 31 |

Protocol · [All 32 cells and intervals](artifacts/factor/audit.json) · Token inventory
