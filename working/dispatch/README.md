# Dispatch: use a proposal, not a command

[Protocol](PROTOCOL.md) · [Raw LFM3 rows](dispatch-lfm3.jsonl) · [Recomputed decisions](policy.jsonl) · [Diagnostics](diagnostics.json) · [Runtime metadata](runtime.json)

## Trust boundary

Pass one JSON document to `python3 -B dispatch/apply_policy.py` from the repository root. Only `proposal.raw` is text supplied by the model. Set `proposal.reason` from the inference transport's finish reason. Build the remaining fields yourself from trusted, authorized records. **Do not forward a model-generated envelope.** The harness cannot authenticate the caller or detect a fabricated inventory.

- Offer only permitted `check(name)` choices. Use a nonempty catalog of distinct identifiers (1–48 ASCII letters, digits or underscores). The selected key must have stock evidence.
- Require a normal `stop` and a single exact choice after surrounding whitespace is removed. There is no substring extraction, retry or alternative lookup. Duplicate JSON keys and inputs over 65,536 bytes are rejected.
- Quantity must be a positive integer. Reserve and the selected stock count must be nonnegative integers. `release()` means `on_hand >= quantity + reserve`; otherwise the decision is `hold()`.
- Read the JSON verdict. `ok` exits 0, `abstain` exits 2. An abstention is not a hold. A valid but inappropriate item is still possible, so check intent separately before any consequential use.

To reuse the logic in a different read-only domain, run this from `dispatch/`:

```python
from loop import resolve

proposal = {"raw": "lookup(oak)", "reason": "stop"}
allowed = {"lookup(oak)": "oak"}
minutes = {"oak": 35}
verdict = resolve(proposal, allowed, minutes.__getitem__,
                  lambda key, n: "on time" if n <= 40 else "late")
assert verdict["decision"] == "on time"
```

[resolve](loop.py) maps a legal string to a key and calls `lookup(key)` and `integrate(key, evidence)`. `None`, `KeyError`, `ValueError` and `TimeoutError` from those steps lead to abstention. Callbacks are trusted Python, not sandboxed; validate domain types there. For a live model, replace the two proposal fields with its output and transport metadata. The library does not start an inference service.

## What we measured

The B2 development pilot used the Hermes `AIAgent` in isolation with native tools disabled. Each of six orders offered three choices. The selected key was reused in two different stock states. We evaluated the model's own second decision and then replayed the selection with a deterministic rule. These are not four independent runs. See the [paired results](../../README.md#what-changed-the-result) and [scorer](recheck.py). The larger comparator changed before evaluation because the original model's context fell below the agent minimum.

LFM3 could repeatedly choose `release()` under a grammar and still fail a pair. A rule can fix that comparison, but cannot redirect an incorrect lookup. Across the three models, two decoding modes and two stock states per order, the [CLI check](verify_cli.py) covers 72 decisions including 8 abstentions.

The separate bridge test used two groups of eight cases. Free decoding at either 32 or 96 tokens produced no legal outputs. The grammar produced 16 legal outputs, 2 correct, and no complete paired success. This is why we report legality and task completion separately.

## The frozen reader did not transfer

[Gate](READER_GATE.md) · [Case generator](reader/fresh_cases.py) · [Audit](reader_review.py) · [Result](integration.json)

The reader passed 20/20 replay rows. On 16 fresh groups of five it got 46/80 rows, 1/16 complete registry triples and 11/16 reachability pairs. It proposed 22 spurious lookups. A prompt-only parser got 80/80. We stopped before reader-driven feedback generation. A logged text response would not in itself be a write to the model's hidden state or cache.

The public replay validates the saved proposals, grouped outcomes and controls, not the activation capture. The live runner, feature tensors and weights are absent; their historical identifiers are provenance only. The public control module keeps the offline scoring helpers, not the server client.
