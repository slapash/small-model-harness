# Cache branch: fork — pass

Prefill each hidden table through the assistant marker, then fork four independent full-cache copies. Append the query key and colon one token at a time. Compare with full, uncached evaluation on the same inputs. Frozen LFM3-1.7B, SDPA/BF16, block-2 writer, Tesla T4, 447.792 s for the probe. Prompt 0 locked on 16 dev sets (dev verdict `pass`).

Held-out: 64 sets × two mappings × four keys. Full = all eight decisions correct. Reverse = full against the opposite mapping. Row metrics out of 512. Agreement compares full-vocabulary top decisions (ties abstain) and raw IDs, including invalid answers; max Δ covers all logits.

|arm|fresh full|cached full|cached rows correct|cached invalid|cached reverse|decisions agree|IDs agree|max abs Δ|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|visible|64|64|512|0|0|512|512|0.34375|
|blank|0|0|0|512|0|512|512|0.328125|
|native|64|64|512|0|0|512|512|0.421875|
|writer|62|62|510|1|0|512|512|0.375|
|wrong|0|0|1|1|62|512|512|0.375|

Cached writer: 254/256 changed pairs correct in both maps. Both writer misses at the set level were already present without the cache. All five arms retained every held-out top decision, despite nonzero logit drift. This is not universal equivalence: the writer and its swapped twin each differed once on dev. Visible and native solved more sets than the writer.

This tests one-token answers to visible keys, not open-ended generation, a cache speedup or numerical equivalence. The native control patches hidden states from the text version; wrong uses the twin writer payload. See [protocol](../../OVERNIGHT_LOG.md) and [receipt](result.json). Replay from the repository root: `python3 -B overnight/cache_replay.py working/cache_branch_fork/result.json`.
