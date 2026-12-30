# Portable span writes: two — dev_visible_gate

Frozen LFM3-1.7B, BF16 SDPA, dev form 0, dev only. B0 joint and B2 late donors see only BOS and one value span; B0 single restarts at BOS per token. Native B0 sees the whole visible table before the query. Each transfer writes one position per token for both keys, not a compression. Each wrong control swaps the two maps of the same keys. Strict fixed-width greedy spans; ties fail. Complete requires all four answers, both requires one key in both maps.

| arm | sets / 10 | exact / 40 | both / 20 | reverse sets / 10 | cumulative prefix | ties |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| visible | 7 | 37 | 17 | 0 | [39, 37] | 0 |
| blank | 0 | 0 | 0 | 0 | [0, 0] | 0 |
| joint | 8 | 38 | 18 | 0 | [39, 38] | 0 |
| late | 4 | 32 | 13 | 0 | [39, 32] | 0 |
| native | 7 | 37 | 17 | 0 | [39, 37] | 0 |
| single | 9 | 39 | 19 | 0 | [39, 39] | 0 |
| joint_wrong | 0 | 0 | 0 | 8 | [0, 0] | 0 |
| late_wrong | 0 | 0 | 0 | 4 | [0, 0] | 0 |
| native_wrong | 0 | 0 | 0 | 7 | [0, 0] | 0 |
| single_wrong | 0 | 0 | 0 | 9 | [0, 0] | 0 |

Text itself lost three dev tables (one first-token failure plus two continuation failures). No held-out inference or portable claim; single’s dev result is diagnostic only.

See [preregistration](../../OVERNIGHT_LOG.md) and [replay](../../overnight/portable_replay.py). GPU process: 110.611 s.
