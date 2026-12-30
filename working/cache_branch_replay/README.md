# Cache branch: replay — pass

Share the prefix before the first value across two binary maps differing in one place. Recompute the entire tail from there, including all four value writes, before forking four tokenwise queries. This is not an in-place update. Compare with full, uncached evaluation on the same inputs. Frozen LFM3-1.7B, SDPA/BF16, block-2 writer, Tesla T4, 504.323 s for the probe. Prompt 0 locked on 16 dev sets (dev verdict `pass`).

Held-out: 64 sets × two mappings × four keys. Full = all eight decisions correct. Reverse = full against the opposite mapping. Row metrics out of 512. Agreement compares full-vocabulary top decisions (ties abstain) and raw IDs, including invalid answers; max Δ covers all logits.

|arm|fresh full|cached full|cached rows correct|cached invalid|cached reverse|decisions agree|IDs agree|max abs Δ|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|visible|64|64|512|0|0|512|512|0.3359375|
|blank|0|0|0|512|0|512|512|0.4296875|
|native|64|64|512|0|0|512|512|0.390625|
|writer|63|63|511|1|0|512|512|0.375|
|wrong|0|0|384|1|63|512|512|0.375|

Cached writer: 63/64 changed pairs correct in both maps, 192/192 untouched pairs correct in both. Both changed answers were correct on 63/64 sets and all 192 unchanged pairs stayed correct. The one invalid answer (row 220, concate, 340 rather than 334) also occurs on the uncached writer; both visible and native get it right. All 512 writer decisions agree with fresh inference, but every row has nonzero logit drift. Replay recomputes all four writes after a shared header, not just the changed address.

This tests one-token answers to visible keys, not open-ended generation, a cache speedup or numerical equivalence. The native control patches hidden states from the text version; wrong uses the twin writer payload. See [protocol](../../OVERNIGHT_LOG.md) and [receipt](result.json). Replay from the repository root: `python3 -B overnight/cache_replay.py working/cache_branch_replay/result.json`.
