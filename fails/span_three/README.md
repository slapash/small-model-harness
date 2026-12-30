# 3-token hidden values — native_gate (test)

Frozen LFM3-1.7B BF16 SDPA, block 2. One position per token, two key lines, two independent maps. After `- key:` the model feeds back its own predictions for 3 steps. A tie anywhere fails the sequence. Each complete set requires all four sequences. The paired column counts keys correct under both maps. Wrong rows get the other map's features; reverse scores compare against that donor.

| Arm | Sets / 32 | Both / 64 | Exact prefix counts / 128 | Reverse sets / 32 | Tied steps |
|---|---:|---:|---|---:|---:|
| visible | 32 | 64 | 128 → 128 → 128 | 0 | 0 |
| blank | 0 | 0 | 0 → 0 → 0 | 0 | 0 |
| native | 16 | 46 | 128 → 117 → 107 | 0 | 3 |
| short | 6 | 28 | 125 → 100 → 84 | 0 | 1 |
| short_wrong | 0 | 0 | 0 → 0 → 0 | 6 | 1 |
| joint | 9 | 35 | 126 → 104 → 92 | 0 | 2 |
| joint_wrong | 0 | 0 | 0 → 0 → 0 | 9 | 2 |

Dev selected form 0 (visible sets: 10/10, 10/10). Primary independent `[BOS, token]`: **native_gate**. Secondary `[BOS, span…]`: **native_gate**. Both use the frozen first three blocks, no learned writer. The visible table is perfect. Native value-only replacement starts every answer correctly but loses 11 sequences at the second token and another 10 at the third. Joint coding recovers more complete sequences than independent coding, but neither is validated: the native intervention itself falls below the gate.

No length prediction, cache, compression, or natural-language generalization tested. `result.json` includes the dev lock and per-step argmax IDs and top two scores. Replay from repo root: `python3 -B overnight/span_replay.py`. Preregistration: `aa00a00`. Device: Tesla T4, 257.761 s inside probe.
