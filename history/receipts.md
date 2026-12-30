# Can a model use a fact supplied during generation?

[Run the residual write](../internals/README.md#write-a-receipt-once) · [Trained encoder](../internals/weights/rank16_fact_encoder.safetensors)

**Text helped. The learned internal update did not beat the controls.** With a short stock revision in text, the model got both answers right on 6 of 8 development pairs. The learned update, a zero update and random noise each scored 2 of 8. The strongest evidence for using the text is the 5 of 6 pairs the model solved when the revision *required* a different answer.

## What changed between the two versions?

LFM3-1.7B had to select an inventory code using stock, reserve and a request. One stock revision (the *receipt*) was missing from the prompt. We used four synthetic inventories, two selection goals per inventory and two possible revisions per goal. The goal and the start of the answer were identical within each pair. The model had to be right under **both** revisions to earn a point. The eight pairs share four inventories; they are not eight independent replications.

| Development condition | Both versions correct / 8 | Evidence |
|---|---:|---|
| Continue without the revision | 2 | Run totals |
| Insert a newline with no revision | 2 | Run totals |
| Insert the revision as text, then the newline | 6 | [Paired targets, answers and continuation lengths](receipts.csv) |
| Encode the revision as a learned internal update | 2 | Run totals |
| Use a zero update | 2 | Run totals |
| Use random noise of the same magnitude | 2 | Run totals |
| Reverse both revisions and scoring targets | 2 | Run totals; not an independent control |

The two no-information conditions each produce one answer per goal and score it against both revisions. Only two pairs have the same target under both revisions, so **2/8 is the ceiling for either baseline**. Their tie cannot establish that interrupting generation is harmless.

With text, 14/16 individual answers were correct. Five of six changed-target pairs passed, as did one of two unchanged-target pairs. In inventory `10000`, goal `1`, the model answered `W` twice when the targets were `W` then `R`. In `10003`, goal `1`, it changed from `X` to `J` when it should have stayed with `X`. The model can miss an important change or react to an irrelevant one.

## Why the generation limit mattered

The initial 1,024-token run scored **0/8** for compact text. With a 16,384-token ceiling, every successful pair included at least one continuation longer than 1,024 tokens. This makes the original limit a material confound. The first run retained only aggregate results, so we cannot classify each original failure. The [client comparison](../working/harness/README.md) encountered a separate output-budget issue.

## What did the internal update learn?

The AGY allocation experiment (B4, E3, seed 17) branches after eight generated tokens, rebuilding the cache from the prefix. A rank-16 encoder takes the receipt’s frozen token embeddings and supplies one residual update at block 10 on the newline. It does not receive the answer or goal. This is not an integration with a running agent.

The encoder had 69,664 trainable parameters. It learned from 32 training examples over 12 epochs to match the text branch’s next-token distributions on a short suffix. Training KL divergence fell from 0.5104 to 0.0583. That measures how closely the encoder fit the teacher, not how often the model selected the right code.

In free generation, the lower training loss did not translate into a higher paired score than zero or noise. The [completed run summary](receipt-summary.json) contains totals and the training curve. The encoder configuration and training-set size come from the original runner and log, not from that summary. Only the text branch has per-pair records here. Equal totals do **not** show that the internal updates produced identical answers or solved the same pairs. This is a negative result for one encoder and one intervention point, not a test of every way to write to a model.

**Control to fix before claiming an advantage.** The alternate condition swaps the two receipts *and the two targets* for the same prefix. This just reverses the pair. It is not an independent wrong-receipt test. A persuasive test would hold the original targets fixed, separate changed from unchanged answers, and compare correct, shuffled, zero and equal-norm updates against the same information in text on unseen inventories.

[Earlier reader and writer studies](README.md) · [Early reading](probes.md) · [Research guide](../README.md)
