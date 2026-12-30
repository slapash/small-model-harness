# 4-token hidden values — native_gate (test)

Frozen LFM3-1.7B BF16 SDPA, block 2. One position per token, two key lines, two independent maps. After `- key:` the model feeds back its own predictions for 4 steps. A tie anywhere fails the sequence. Each complete set requires all four sequences. The paired column counts keys correct under both maps. Wrong rows get the other map's features; reverse scores compare against that donor.

| Arm | Sets / 32 | Both / 64 | Exact prefix counts / 128 | Reverse sets / 32 | Tied steps |
|---|---:|---:|---|---:|---:|
| visible | 29 | 61 | 128 → 126 → 126 → 125 | 0 | 0 |
| blank | 0 | 0 | 0 → 0 → 0 → 0 | 0 | 0 |
| native | 11 | 38 | 127 → 115 → 109 → 99 | 0 | 0 |
| short | 1 | 12 | 126 → 93 → 75 → 56 | 0 | 5 |
| short_wrong | 0 | 0 | 0 → 0 → 0 → 0 | 1 | 5 |
| joint | 5 | 23 | 127 → 106 → 94 → 76 | 0 | 2 |
| joint_wrong | 0 | 0 | 0 → 0 → 0 → 0 | 5 | 2 |

Dev selected form 1 (visible sets: 8/10, 10/10). Primary independent `[BOS, token]`: **native_gate**. Secondary `[BOS, span…]`: **native_gate**. Both use the frozen first three blocks, no learned writer. Visible passes narrowly (29/32); native misses only one first token but loses 28 more rows on continuation. Joint encoding retains more complete rows than independent encoding, yet neither clears the benchmark. A failed native control rules out attributing the loss solely to the external encoder.

No length prediction, cache, compression, or natural-language generalization tested. `result.json` includes the dev lock and per-step argmax IDs and top two scores. Replay from repo root: `python3 -B overnight/span_replay.py`. Preregistration: `aa00a00`. Device: Tesla T4, 392.36 s inside probe.
