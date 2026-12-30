# 2-token hidden values — native_gate (test)

Frozen LFM3-1.7B BF16 SDPA, block 2. One position per token, two key lines, two independent maps. After `- key:` the model feeds back its own predictions for 2 steps. A tie anywhere fails the sequence. Each complete set requires all four sequences. The paired column counts keys correct under both maps. Wrong rows get the other map's features; reverse scores compare against that donor.

| Arm | Sets / 32 | Both / 64 | Exact prefix counts / 128 | Reverse sets / 32 | Tied steps |
|---|---:|---:|---|---:|---:|
| visible | 30 | 62 | 128 → 126 | 0 | 0 |
| blank | 0 | 0 | 0 → 0 | 0 | 0 |
| native | 14 | 42 | 128 → 106 | 0 | 1 |
| short | 9 | 32 | 124 → 90 | 0 | 1 |
| short_wrong | 0 | 0 | 0 → 0 | 9 | 1 |
| joint | 8 | 31 | 126 → 89 | 0 | 0 |
| joint_wrong | 0 | 0 | 0 → 0 | 8 | 0 |

Dev selected form 0 (visible sets: 10/10, 10/10). Primary independent `[BOS, token]`: **native_gate**. Secondary `[BOS, span…]`: **native_gate**. Both use the frozen first three blocks, no learned writer. The native oracle got the first token on all 128 queries but lost 22 at the second, versus just two losses in visible text. Even contextualized donor states at the value positions alone were insufficient for reliable continuation. This invalidates a writer-specific diagnosis; encoding the two tokens together did not restore the oracle baseline.

No length prediction, cache, compression, or natural-language generalization tested. `result.json` includes the dev lock and per-step argmax IDs and top two scores. Replay from repo root: `python3 -B overnight/span_replay.py`. Preregistration: `aa00a00`. Device: Tesla T4, 232.712 s inside probe.
