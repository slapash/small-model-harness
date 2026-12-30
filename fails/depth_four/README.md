# Native span restoration: four — visible_gate

Frozen LFM3-1.7B, BF16 SDPA, dev form 0, test. B0/B1/B2 restore 8 value positions with the matching visible prefix states. Halo restores 18 B0 positions including downstream neighbors, not an equal-budget writer. No donor sees the query. Each wrong control swaps the two maps of the same keys. Strict fixed-width greedy spans; ties fail. Complete requires all four answers, both requires one key in both maps.

| arm | sets / 32 | exact / 128 | both / 64 | reverse sets / 32 | cumulative prefix | ties |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| visible | 27 | 123 | 59 | 0 | [127, 125, 124, 123] | 0 |
| blank | 0 | 0 | 0 | 0 | [0, 0, 0, 0] | 0 |
| b0 | 27 | 123 | 59 | 0 | [127, 125, 124, 123] | 0 |
| b1 | 27 | 123 | 59 | 0 | [127, 125, 124, 123] | 0 |
| b2 | 5 | 78 | 23 | 0 | [127, 114, 96, 78] | 1 |
| halo | 27 | 123 | 59 | 0 | [127, 125, 124, 123] | 0 |
| b0_wrong | 0 | 0 | 0 | 27 | [0, 0, 0, 0] | 0 |
| b1_wrong | 0 | 0 | 0 | 27 | [0, 0, 0, 0] | 0 |
| b2_wrong | 0 | 0 | 0 | 5 | [0, 0, 0, 0] | 1 |
| halo_wrong | 0 | 0 | 0 | 27 | [0, 0, 0, 0] | 0 |

Visible text lost five distinct tables (27/32 complete, 123/128 rows). B0, B1 and halo matched those counts; B2 lost continuations after 127/128 correct first tokens, ending at 78/128. This is descriptive only: the text baseline missed the gate, so no four-token efficacy claim.

See [preregistration](../../OVERNIGHT_LOG.md) and [replay](../../overnight/depth_replay.py). GPU process: 466.625 s.
