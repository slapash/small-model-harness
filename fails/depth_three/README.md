# Native span restoration: three — visible_gate

Frozen LFM3-1.7B, BF16 SDPA, dev form 0, test. B0/B1/B2 restore 6 value positions with the matching visible prefix states. Halo restores 16 B0 positions including downstream neighbors, not an equal-budget writer. No donor sees the query. Each wrong control swaps the two maps of the same keys. Strict fixed-width greedy spans; ties fail. Complete requires all four answers, both requires one key in both maps.

| arm | sets / 32 | exact / 128 | both / 64 | reverse sets / 32 | cumulative prefix | ties |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| visible | 28 | 124 | 60 | 0 | [126, 125, 124] | 0 |
| blank | 0 | 0 | 0 | 0 | [0, 0, 0] | 0 |
| b0 | 28 | 124 | 60 | 0 | [126, 125, 124] | 0 |
| b1 | 27 | 123 | 59 | 0 | [125, 124, 123] | 0 |
| b2 | 14 | 100 | 42 | 0 | [126, 110, 100] | 1 |
| halo | 28 | 124 | 60 | 0 | [126, 125, 124] | 0 |
| b0_wrong | 0 | 0 | 0 | 28 | [0, 0, 0] | 0 |
| b1_wrong | 0 | 0 | 0 | 27 | [0, 0, 0] | 0 |
| b2_wrong | 0 | 0 | 0 | 14 | [0, 0, 0] | 1 |
| halo_wrong | 0 | 0 | 0 | 28 | [0, 0, 0] | 0 |

Four visible errors on four separate tables put the text control below 90% complete sets, despite 124/128 exact rows. B0 matched that count and B2 lost 24 more rows on net. Descriptive only: neither a validated rescue nor evidence of writer failure.

See [preregistration](../../OVERNIGHT_LOG.md) and [replay](../../overnight/depth_replay.py). GPU process: 338.945 s.
