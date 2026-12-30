# Portable span writes: four — pass

Frozen LFM3-1.7B, BF16 SDPA, dev form 1, test. B0 joint and B2 late donors see only BOS and one value span; B0 single restarts at BOS per token. Native B0 sees the whole visible table before the query. Each transfer writes one position per token for both keys, not a compression. Each wrong control swaps the two maps of the same keys. Strict fixed-width greedy spans; ties fail. Complete requires all four answers, both requires one key in both maps.

| arm | sets / 32 | exact / 128 | both / 64 | reverse sets / 32 | cumulative prefix | ties |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| visible | 31 | 127 | 63 | 0 | [128, 128, 127, 127] | 0 |
| blank | 0 | 0 | 0 | 0 | [0, 0, 0, 0] | 0 |
| joint | 31 | 127 | 63 | 0 | [128, 128, 127, 127] | 1 |
| late | 4 | 85 | 28 | 0 | [126, 114, 104, 85] | 1 |
| native | 31 | 127 | 63 | 0 | [128, 128, 127, 127] | 0 |
| single | 30 | 126 | 62 | 0 | [128, 128, 126, 126] | 0 |
| joint_wrong | 0 | 0 | 0 | 31 | [0, 0, 0, 0] | 1 |
| late_wrong | 0 | 0 | 0 | 4 | [0, 0, 0, 0] | 1 |
| native_wrong | 0 | 0 | 0 | 31 | [0, 0, 0, 0] | 0 |
| single_wrong | 0 | 0 | 0 | 30 | [0, 0, 0, 0] | 0 |

A value-only B0 donor matched the text and native counts; the first joint loss came on token three. B2 joint retained only 85 complete rows and four entire sets. Independent B0 vectors also reached 30 sets: this is not evidence that the donor needs intra-span context.

See [preregistration](../../OVERNIGHT_LOG.md) and [replay](../../overnight/portable_replay.py). GPU process: 472.113 s.
