# Isolating one edit among four hidden binary values

**PASS** · Flipping one of four binary payloads changed precisely its answer on every table. Repeated labels and unchanged neighbors rule out a strategy based only on the complementary label. Standalone donors also solved every set; no learned writer advantage over that simple donor bank. Both maps were freshly evaluated, not edited in a live cache.

Test. Each set requires every address correct under both assignments. Full-vocabulary next token, ties fail. Wrong uses the other assignment, scored against the original; reverse sets use the opposite target. This checks the swap, not a replication. Blank always sees the same neutral slots.

| Arm | Complete sets | Correct rows | Both changed | Both stable | Reverse sets | Invalid (ties) |
|---|---:|---:|---:|---:|---:|---:|
| blank | 0/64 | 0/512 | 0/64 | 0/192 | 0/64 | 512 (0) |
| native | 63/64 | 511/512 | 63/64 | 192/192 | 0/64 | 0 (0) |
| raw | 41/64 | 473/512 | 52/64 | 176/192 | 0/64 | 29 (5) |
| standalone | 64/64 | 512/512 | 64/64 | 192/192 | 0/64 | 0 (0) |
| visible | 63/64 | 511/512 | 63/64 | 192/192 | 0/64 | 0 (0) |
| writer | 64/64 | 512/512 | 64/64 | 192/192 | 0/64 | 0 (0) |
| wrong | 0/64 | 384/512 | 0/64 | 192/192 | 64/64 | 0 (0) |

Dev visible forms (complete sets): 16/16, 16/16. Locked form 0 (zero-based), dev verdict `pass`. Frozen BF16 SDPA, post-block 2, no cache/LoRA. Tesla T4, 278.127 s probe. [Protocol](../../OVERNIGHT_LOG.md) · [Unmodified receipt](result.json) · `python3 -B overnight/replay.py working/hidden_values_edit/result.json` from root.
