# Small Model Harness

Can a small, frozen language model use tools more reliably if a harness helps it read, decide or check its work? We study that question with LFM3-1.7B and smaller or specialized assistants. The unit of success is **a correct task outcome**, not a legal tool call or a convincing critique.

The clearest gains came from giving the harness a narrow job it could check. In an inventory task, grammar alone solved 0/6 paired orders; grammar plus a stock rule solved 5/6. By contrast, adding a reviewer to a client that could already finish its answers fixed none of its errors. These are small, separate experiments, not a pooled benchmark.

**[Run the internal read/write code](internals/README.md)** · [Trained weights](internals/weights/manifest.json). The optional Python package includes hidden-state probes, a reader, native KV injection, a gated KV writer and a rank-16 residual encoder. It is separate from the text harness and offline scoring scripts.

## Research guide

| Question | Finding | Evidence |
|---|---|---|
| Does a valid tool call do the right thing? | All 16 calls in one probe were legal; only two were right. | [Dispatch and routing](dispatch/README.md) |
| Does the model need to decide at all? | A rule solved all 24 tool pairs. They contain only 42 distinct states. | [Tool selection](tools/README.md) |
| Can a second pass repair an answer? | Blind arithmetic review fixed four answers and broke four. | [Arithmetic](arithmetic/README.md) |
| Does a different client or reviewer help? | Pi, assisted Pi and Hermes missed the same task after the output cap was corrected. | [Client comparison](harness/README.md) |
| Can specialists catch mistakes? | d1 flagged two correct queries. Role extraction helped detect swapped arguments, but could not establish intent. | [SQL review and GLiNER](harness/review.md) |
| Can a reader use internal state better than text? | A graph reader solved 512/512 cases against 505/512 for a strong text baseline. Other controls closed much of the gap. | [Graph study](history/graph.md) · [ARC and early reading](history/probes.md) |
| Can the model use a fact supplied mid-answer? | Text solved 6/8 development pairs. A learned internal update solved 2/8, tied with zero and random updates. | [Text vs internal updates](history/receipts.md) · [Earlier writer studies](history/README.md) |

**Open question:** [Can the harness learn when to intervene?](harness/calibration.md) This is a proposed experiment with independent feedback and a held-out evaluation, not a deployed learning loop. [Related work](history/related.md) distinguishes outside mechanisms from findings here.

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

## How to read the evidence

The study pages explain the controls and what would change the conclusion. Evidence comes in three forms:

- **Saved predictions:** the verifier can score them again, as in [dispatch](dispatch/README.md) and the [arithmetic pilot](arithmetic/README.md).
- **Parsed answers, grades or votes:** the verifier can recount comparisons but cannot reconstruct the missing generations or private tests. See [client outcomes](harness/clients.json) and [receipt pairs](history/receipts.csv).
- **Historical reports:** the [research history](history/README.md) preserves aggregate results, failed controls and limits on interpretation. Checking a file’s digest is not independent confirmation of a result.

The repository contains selected code, synthetic examples, compact evidence and three trained auxiliary checkpoints. No conversation logs, base-model weights or third-party benchmark corpora are included.

[MIT](LICENSE) covers the original code and documentation. References to other projects, datasets and model outputs do not relicense their source materials.
