# Portable span writes: three — pass

Frozen LFM3-1.7B, BF16 SDPA, dev form 0, test. B0 joint and B2 late donors see only BOS and one value span; B0 single restarts at BOS per token. Native B0 sees the whole visible table before the query. Each transfer writes one position per token for both keys, not a compression. Each wrong control swaps the two maps of the same keys. Strict fixed-width greedy spans; ties fail. Complete requires all four answers, both requires one key in both maps.

| arm | sets / 32 | exact / 128 | both / 64 | reverse sets / 32 | cumulative prefix | ties |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| visible | 30 | 126 | 62 | 0 | [128, 127, 126] | 0 |
| blank | 0 | 0 | 0 | 0 | [0, 0, 0] | 0 |
| joint | 29 | 125 | 61 | 0 | [128, 127, 125] | 0 |
| late | 12 | 101 | 38 | 0 | [127, 109, 101] | 1 |
| native | 30 | 126 | 62 | 0 | [128, 127, 126] | 0 |
| single | 30 | 126 | 62 | 0 | [128, 127, 126] | 0 |
| joint_wrong | 0 | 0 | 0 | 29 | [0, 0, 0] | 0 |
| late_wrong | 0 | 0 | 0 | 12 | [0, 0, 0] | 1 |
| native_wrong | 0 | 0 | 0 | 30 | [0, 0, 0] | 0 |
| single_wrong | 0 | 0 | 0 | 30 | [0, 0, 0] | 0 |

All 128 starts were correct with the early value-only donor. Three continuations failed; the donor cleared the 29-table minimum exactly. Moving the same type of value-only encoding to block 2 lost 17 complete tables net. This does not establish equivalence to visible text or a need for joint encoding.

See [preregistration](../../OVERNIGHT_LOG.md) and [replay](../../overnight/portable_replay.py). GPU process: 305.19 s.
