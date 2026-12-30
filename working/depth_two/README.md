# Native span restoration: two — pass

Frozen LFM3-1.7B, BF16 SDPA, dev form 0, test. B0/B1/B2 restore 4 value positions with the matching visible prefix states. Halo restores 14 B0 positions including downstream neighbors, not an equal-budget writer. No donor sees the query. Each wrong control swaps the two maps of the same keys. Strict fixed-width greedy spans; ties fail. Complete requires all four answers, both requires one key in both maps.

| arm | sets / 32 | exact / 128 | both / 64 | reverse sets / 32 | cumulative prefix | ties |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| visible | 31 | 127 | 63 | 0 | [128, 127] | 0 |
| blank | 0 | 0 | 0 | 0 | [0, 0] | 0 |
| b0 | 31 | 127 | 63 | 0 | [128, 127] | 0 |
| b1 | 31 | 127 | 63 | 0 | [128, 127] | 0 |
| b2 | 20 | 113 | 50 | 0 | [128, 113] | 0 |
| halo | 31 | 127 | 63 | 0 | [128, 127] | 0 |
| b0_wrong | 0 | 0 | 0 | 31 | [0, 0] | 0 |
| b1_wrong | 0 | 0 | 0 | 31 | [0, 0] | 0 |
| b2_wrong | 0 | 0 | 0 | 20 | [0, 0] | 0 |
| halo_wrong | 0 | 0 | 0 | 31 | [0, 0] | 0 |

B0 recovers 11 additional complete sets vs B2. B1 also matches visible counts. B2 retains every first token but misses 15 continuations. A wider restoration is unnecessary to clear this gate; these are native oracles, not context-free writes.

See [preregistration](../../OVERNIGHT_LOG.md) and [replay](../../overnight/depth_replay.py). GPU process: 264.103 s.
