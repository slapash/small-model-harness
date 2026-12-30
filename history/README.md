# What helped, what failed, and what the controls ruled out

[Read/write implementations](../internals/README.md) · [Trained reader, KV writer and encoder](../internals/weights/manifest.json)

[ARC answer selection and early hidden-state probes](probes.md) · [Giving the model a missing fact during generation](receipts.md)

The original question was whether a small module could make a frozen language model a better decision maker. The most useful distinction turned out to be between **choosing the right operation**, **computing its answer**, and **communicating that answer**. A system can be perfect at the last two while failing the first.

This directory contains historical reports and sanitized aggregate audits, **not** a replay of the original training or inference. Some entries refer to original experiment labels and file names for provenance. The root verifier checks the integrity of the included data and recounts the compact-text receipt pairs, not the underlying historical runs. For replayable results, see [dispatch](../working/dispatch/README.md), [arithmetic](../fails/arithmetic/README.md) and [tools](../working/tools/README.md). These are different experiments; do not pool the scores.

## Graphs, hidden states and cache interventions

[Eight studies and their controls](graph.md) follow a graph specialist from shortcut detection through cache interventions and message-breaking tests. On fresh 5–8 hop cases the learned system scored 512/512. A short text message selected on development data reached 505/512 with native decoding. When choices were forced, the two methods tied. The stopping controller reached 511/512. The cache intervention on ARC did not establish an advantage over the static baseline. The graph result is about a controlled interface, not a general reasoning gain.

## Routing and grounded answers

[Audit counts](audit.json) · [Integrity checks](integrity.json)

- **[Switchboard](switchboard.json).** In each of two training runs (seeds 17 and 41) on the same 1,024 synthetic test cases, the frozen model with the bus scored 8 and the shared system without a reply scored 259. With replies the shared system reached 1,024, but so did a mismatched adapter. This does not show that switching specialists was necessary. The separate CPU Relay study with MiniLM did not establish an adaptive advantage over a fixed route either.
- **Fieldkit.** Five of seven conditions were available. Rules supplied 1,050 grounded answers and 420 refusals. The base direct condition had 414 malformed outputs and **zero** grounded answers: the six apparent successes were five unsupported claims and one wrong value. The base tools condition had 1,271 malformed outputs. The two learned conditions (`shared17.direct` and `shared41.direct`) produced **1,464 and 1,387 malformed outputs**, respectively, out of 1,470 each. Neither produced a grounded answer. Missing conditions are not zeroes.
- **Catalog pilot.** All 16 calls were legal; only two were correct. Valid syntax alone is a weak metric for tool choice.

## Table questions and decoding budget

On 200 matched WikiTableQuestions examples the longer thinking condition (2,048 tokens) scored 115, compared with 72 for the 24-token prefill condition, 70 for k=3 and 37 for brief responses. Falling back on empty answers rescued ten cases (125 total); a cap-based variant reached 126. Both policies were chosen after inspecting results, not validated on a new sample. On a 24-item DFlash2 comparison both sides scored 13, with 19 identical answers and reported times of 16.25 versus 7.43 seconds. This is not an equivalence test. A later 5/24 reserve result included rate-limit failures and cannot be interpreted as accuracy. See [audit](audit.json) and [integrity](integrity.json). No benchmark corpus is redistributed.

## Reading an intention versus transporting an answer

[Interface audit](interfaces.json) · [Row reuse and control audit](integrity.json)

- **E1–E2.** Probe results for intent (35/66) and ordered arguments (4/12) came from different layers. A paired check succeeded on 1/4. Getting the operation right does not settle which argument plays which role.
- **E3–E3R.** The first 96/96 used just four graphs and 66 absent targets. In the revised cache experiment correct messages scored 96/96 and 256/256 on the fresh set; masking them gave 1/96 and 5/256. With alternate messages the result was 0/256 **against the original target**. The reported retargeted aggregate was 256/256, with only six examples available for inspection. A text comparison reached 82/96. This supports transport of a supplied answer, not discovery of the right query.
- **E5–E7.** Strict generation gave 0/96 at a 256-token budget and 4/48 at 640 on different subsets. The E6 lookup study exposed text shortcuts: 45.83% on v3, 58.78% in an exploratory analysis and 46.63% under the changed v4 design are not a controlled progression. Tap 15 is the output of block 14. E7 had 16 rows but just two distinct starts and no complete successes.
- **E8/E8b.** The text rule achieved 576/576 across a mixture of sets including reused examples. There were only 384 distinct graph/operation/target combinations. A strong text baseline belongs in any comparison with a hidden channel.

## Reader transfer and writer readiness (B1–B2)

The [first reader](reader-1.json) reported 95.83% on its triple metric. The uncertainty interval for the tap 15 advantage over tap 14 crossed zero. The [second reader](reader-2.json) had an invalid 144-case strict comparison. In the [frozen transfer test](../working/dispatch/README.md), replay was 20/20 but only one of 16 fresh groups had a correct triple. A prompt parser solved all 16. Reader-driven feedback stopped there.

The [writer audit](writer-audit.json) identified failures in the original offline checks and command-line behavior. The [repaired offline checks](writer-offline.json) covered 59 tests, 26 checks, 48 edge pairs and 48 distractor pairs; 83 historical and 22 rebuilt hashes matched. **Not validated on the real model runtime.** A passing offline test is not a successful hidden-state write.

## What survived in the public harness

1. [Dispatch](../working/dispatch/README.md): constrain proposals and let trusted code apply evidence. On six development orders LFM3 went from zero complete successes to five with both interventions; the grammar alone did not help. A legal but wrong selection remains possible.
2. [Arithmetic](../fails/arithmetic/README.md): blind review fixed four and broke four. Under the 160-token limit, 66 of 120 measured calls hit the length limit. The prompt examples did not establish a replacement for review.
3. [Tool policies](../working/tools/README.md): the state-aware rule was already perfect. A binding defect invalidated the retrieval comparison, and several states were repeated. The maintenance patch is not a corrected performance estimate.

[Related work and source checks](related.md) explain why the adapter and proof-training results motivated experiments rather than serving as evidence for this harness.
