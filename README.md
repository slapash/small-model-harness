# Small Model Harness

A read-only Python harness for small local language models. The model picks **what to look up**. Code checks that the request is allowed, reads the selected record and applies a rule. An invalid proposal or missing record produces an abstention, not a guess.

We built this to find out which parts of an agent loop a small model can handle. On six paired inventory orders, LFM3-1.7B solved **0/6** with ordinary decoding, **0/6** with a grammar alone and **5/6** with the grammar plus a deterministic stock check. We did not train the model. We moved the arithmetic into code. It could still pick the wrong item.

## Try it offline

Use Python 3.11+ and Git. No model download, API key, GPU or Python package installation is needed for the commands below.

```sh
git clone https://github.com/slapash/small-model-harness.git
cd small-model-harness
printf '%s\n' '{"proposal":{"raw":"check(lake)","reason":"stop"},"catalog":["lake","oak"],"stock":{"lake":9,"oak":40},"quantity":7,"reserve":2}' | python3 -B dispatch/apply_policy.py
```

The decision is `release()` because 9 covers the order of 7 plus the reserve of 2. Change the stock for `lake` to 8 and the decision becomes `hold()`. Change `stop` to `length` to see the harness reject an incomplete response. **Nothing is ordered, released or modified.** The example supplies a model proposal by hand. [Use your own model output or adapt the lookup](dispatch/README.md).

```sh
python3 -B scripts/verify --full
```

This checks [data digests](SHA256SUMS), runs tests, replays saved decisions and scores, and checks the separate development fix. Omit `--full` to skip the Git-dependent patch test. A successful replay means the saved results check out, **including failed experiments**. It does not rerun inference or training.

## What changed the result?

An order counts only if the route is right **and** both inventory versions get the right decision. Each column is out of six orders, not twelve independent trials. The last two columns reuse the same route proposals and substitute code for the final decision.

| Model | Ordinary | Grammar | Ordinary + rule | Grammar + rule |
|---|---:|---:|---:|---:|
| LFM3-1.7B | 0 | 0 | 4 | 5 |
| LFM2.5-1.2B | 0 | 0 | 0 | 2 |
| Qwen3.5-4B | 3 | 3 | 5 | 5 |

This is a development pilot, not a model ranking. These orders are now public. Use fresh, independently constructed cases to test generalization.

## Findings and evidence

| Question | Finding | What you can inspect |
|---|---|---|
| Can constrained generation select the right action? | In a separate test, all 16 outputs were legal but only 2 were correct. | [Dispatch, controls and reader transfer](dispatch/README.md) · [scores](dispatch/metrics.json) |
| Can a trained reader identify when to look something up? | It replayed 20/20 old rows but solved only 1/16 new three-case groups. A simple text rule solved all 16. | [Saved predictions](dispatch/reader/out/predictions.jsonl) · [controls](dispatch/integration.json) |
| Can worked corrections replace a review turn? | Neither beat the first answer on individual accuracy. The output limit cut off 66 of 120 generations. | [Arithmetic recount](arithmetic/README.md) · [raw outputs](arithmetic/raw.jsonl) |
| Did retrieved examples help tool selection? | The rule already solved every pair. A serialization bug invalidated the retrieval comparison. No LLM ran in this study. | [Tool policy audit](tools/README.md) · [development fix](tools_dev/README.md) |
| Did learned internal messages help? | A graph specialist worked; a strong text control nearly matched it. Reliable delivery of a known answer did not establish understanding. | [Eight graph and cache studies](history/graph.md) · [reader, writer, routing and table audits](history/README.md) |
| What motivated the follow-ups? | We separated supervised training results from inference claims and audited prompt overlap. | [HydraStream and Riemann-8K source review](history/related.md) |

The historical studies are summaries and aggregate audits. For the later studies we include portable code, synthetic inputs, predictions and offline checks, not the original inference environments. We retain software versions and the hardware backend for context. Machine paths, server addresses, private sessions, third-party corpora, model weights and training checkpoints are not distributed. This is not a production agent or a plug-in that grants tool permissions.

[MIT](LICENSE) covers the original code and documentation. References to other projects, datasets and model outputs do not relicense their source materials.
