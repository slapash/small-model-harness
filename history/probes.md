# Can we read a better answer from a frozen model?

[Read a prefix and fit the E1 probes](../internals/README.md#read-a-prefix) · [Probe implementation](../internals/probe.py)

A probe can rank answers by risk, select a different option, or recover an intermediate fact. Those are three different outcomes. Only the second one changes the answer here. None of these probes writes into the model.

[Aggregate measurements](probes.json) · [Earlier reader and writer experiments](README.md) · [Agent results](../working/harness/README.md)

## Can a small head pick a better science answer?

On [AI2 ARC](https://allenai.org/data/arc), a learned head receives the frozen model’s four option scores plus layer-22 representations of the question, options and answer cue. We compared ranks 8 and 16 at seeds 17, 41 and 73. The donor control keeps a question’s own scores but replaces the spans with another question’s spans by cyclic permutation.

| Split | Frozen scores | Change across six fits | Paired bootstrap intervals vs frozen |
|---|---:|---:|---|
| Easy | 1,207 / 2,346 | +4.65 to +6.01 percentage points | All above zero |
| Challenge | 487 / 1,151 | −0.43 to +1.65 points | All include zero |

The Easy fits got 1,316–1,348 right. A donor penalty suggests that the head uses question-specific information. On Challenge, using that information did not reliably beat the original answer. These are six fits on the **same questions**, not six independent replications. The result supports a narrow option selector on Easy, not a general reasoning improvement.

## Can we tell when to distrust an answer?

A separate run tracked how option scores changed across depth. AUROC measures ranking, not the fraction of answers corrected. Here 0.5 corresponds to random ranking.

| Signal | Challenge | Easy |
|---|---:|---:|
| Gap between top scores | 0.621 | 0.667 |
| Telemetry | 0.633 | 0.692 |
| Score trajectory alone | 0.611 | 0.690 |
| Telemetry + trajectory | 0.628 | 0.694 |
| Shuffled trajectory | 0.385 | 0.342 |

The hybrid changed the telemetry result by less than 0.005 on either split, in opposite directions. One below-chance shuffle is not a stable null estimate. The Easy baseline here was 1,213 correct, not the 1,207 in the span study; do not pool the runs. A useful routing test would compare final accuracy at matched coverage and cost against cheap confidence signals.

## Does the start of generation reveal the task state?

In a separate allocation and scheduling study, we tried to recover both a binding and a relation before the answer was complete. We sampled seven model sites (layers 2, 6, 10, 14, 18 and 22 plus the final normalization) at six token positions (0, 1, 4, 8, 16 and 32). This was a **development** study: both the site and probe regularization used development performance. At the selected site (layer 14), all 42 development examples reached step 8.

| Features | Both facts correct at step 8, out of 42 assigned |
|---|---:|
| Generation hidden states plus other features | 16 |
| Prefill plus non-hidden features | 16 |
| Non-hidden features combined | 15 |
| Shuffled states | 14 |
| Prefill alone | 13 |

Prefill already includes the model’s internal state after reading the prompt. The tie tells us that adding **generation-time** states did not improve this count. It does not tell us that text alone is equivalent. [The full set of controls](probes.json) includes shuffled labels and random projection.

The underlying model got 64/64 training and 40/42 development tasks right. Both scheduling misses ended at the generation limit, not with a completed wrong answer. The original rows record 2,048 generated tokens in each case; the public summary retains only the stop category and counts. Only two development worlds failed, below the minimum of ten for studying failure prediction. **Inconclusive for risk prediction.** Compare the [client budget correction](../working/harness/README.md) before treating a cutoff as a model error.

**Run details.** Frozen LiquidAI/LFM3-1.7B (`f72dfe953f534820b0cbbbff63b003fd2d43ced5`), thinking enabled, 65,536-token context, seed 17. Each family had eight training and four development worlds with four variants each, plus five development controls. Variants of a world are correlated. The early-read counts reconstruct integer totals from the saved rates and assigned denominator; stop counts come from the 106 recorded outcomes.

## Does reading a fact mean we can write it back?

No. [The follow-up experiment](receipts.md) withholds a stock update and compares supplying it as text with encoding it as a single change to a hidden state. This separates recovering information the model already had from supplying a fact it never saw.

**Evidence boundary.** These are summaries from the AGY experiments, not a training reproduction. The repository includes per-fit metrics and controls, not the benchmark text, backbone weights, fitted E1 probes or private generation traces.
