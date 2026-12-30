# Two hidden values, two visible keys

**PASS** · The same two independently written symbols support either query. Native states from a generic sentence also suffice, so this is not a unique advantage of the learned writer. The two values are complementary; one bit could solve both. This alone does not establish independent storage.

Test. Each set requires every address correct under both assignments. Full-vocabulary next token, ties fail. Wrong uses the other assignment, scored against the original; reverse sets use the opposite target. This checks the swap, not a replication. Blank always sees the same neutral slots.

| Arm | Complete sets | Correct rows | Both changed | Both stable | Reverse sets | Invalid (ties) |
|---|---:|---:|---:|---:|---:|---:|
| blank | 0/64 | 0/256 | 0/128 | — | 0/64 | 256 (0) |
| native | 64/64 | 256/256 | 128/128 | — | 0/64 | 0 (0) |
| raw | 52/64 | 242/256 | 114/128 | — | 0/64 | 9 (0) |
| standalone | 64/64 | 256/256 | 128/128 | — | 0/64 | 0 (0) |
| visible | 64/64 | 256/256 | 128/128 | — | 0/64 | 0 (0) |
| writer | 64/64 | 256/256 | 128/128 | — | 0/64 | 0 (0) |
| wrong | 0/64 | 0/256 | 0/128 | — | 64/64 | 0 (0) |

Dev visible forms (complete sets): 16/16, 16/16. Locked form 0 (zero-based), dev verdict `pass`. Frozen BF16 SDPA, post-block 2, no cache/LoRA. Tesla T4, 152.55 s probe. [Protocol](../../OVERNIGHT_LOG.md) · [Unmodified receipt](result.json) · `python3 -B overnight/replay.py working/hidden_values_pair/result.json` from root.
