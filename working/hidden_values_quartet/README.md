# Four hidden values with deranged reassignment

**PASS** · All four positions tracked a reassignment with no value text in the recipient. The writer missed one third-position answer outside the four labels. The frozen standalone donor was perfect, so these data support multiple readable slots, not superiority over direct donor capture or any need to train a writer. Each table uses four distinct symbols; a one-slot edit with repetition tests a stricter condition.

Test. Each set requires every address correct under both assignments. Full-vocabulary next token, ties fail. Wrong uses the other assignment, scored against the original; reverse sets use the opposite target. This checks the swap, not a replication. Blank always sees the same neutral slots.

| Arm | Complete sets | Correct rows | Both changed | Both stable | Reverse sets | Invalid (ties) |
|---|---:|---:|---:|---:|---:|---:|
| blank | 0/64 | 0/512 | 0/256 | — | 0/64 | 512 (0) |
| native | 61/64 | 509/512 | 253/256 | — | 0/64 | 2 (1) |
| raw | 37/64 | 469/512 | 217/256 | — | 0/64 | 25 (0) |
| standalone | 64/64 | 512/512 | 256/256 | — | 0/64 | 0 (0) |
| visible | 63/64 | 511/512 | 255/256 | — | 0/64 | 1 (0) |
| writer | 63/64 | 511/512 | 255/256 | — | 0/64 | 1 (0) |
| wrong | 0/64 | 0/512 | 0/256 | — | 63/64 | 1 (0) |

Dev visible forms (complete sets): 16/16, 16/16. Locked form 0 (zero-based), dev verdict `pass`. Frozen BF16 SDPA, post-block 2, no cache/LoRA. Tesla T4, 272.668 s probe. [Protocol](../../OVERNIGHT_LOG.md) · [Unmodified receipt](result.json) · `python3 -B overnight/replay.py working/hidden_values_quartet/result.json` from root.
