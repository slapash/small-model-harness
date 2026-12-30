# Cache branch: chunk — pass

Fork after the final value. Append the entire suffix including the assistant marker, query key and colon as a single chunk on each copy. Compare with full, uncached evaluation on the same inputs. Frozen LFM3-1.7B, SDPA/BF16, block-2 writer, Tesla T4, 404.447 s for the probe. Prompt 0 locked on 16 dev sets (dev verdict `pass`).

Held-out: 64 sets × two mappings × four keys. Full = all eight decisions correct. Reverse = full against the opposite mapping. Row metrics out of 512. Agreement compares full-vocabulary top decisions (ties abstain) and raw IDs, including invalid answers; max Δ covers all logits.

|arm|fresh full|cached full|cached rows correct|cached invalid|cached reverse|decisions agree|IDs agree|max abs Δ|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|visible|64|64|512|0|0|512|512|0.5625|
|blank|0|0|0|512|0|512|512|0.53125|
|native|64|64|512|0|0|512|512|0.5|
|writer|64|63|511|1|0|511|512|0.40625|
|wrong|0|0|0|1|63|511|512|0.40625|

Cached writer: 255/256 changed pairs correct in both maps. The chunk continuation lost one writer decision on `bron` (row 483): the fresh 21.125 vs 21.0 became a 21.0 tie. The returned top ID stayed 766, so raw ID agreement would hide the miss. The reversed arm mirrors it at row 487; visible and native were correct. This passes the decision threshold, not exact cache parity.

This tests one-token answers to visible keys, not open-ended generation, a cache speedup or numerical equivalence. The native control patches hidden states from the text version; wrong uses the twin writer payload. See [protocol](../../OVERNIGHT_LOG.md) and [receipt](result.json). Replay from the repository root: `python3 -B overnight/cache_replay.py working/cache_branch_chunk/result.json`.
