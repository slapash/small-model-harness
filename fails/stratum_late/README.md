# Lexical value transport: late token IDs

**dev only — learned writer: `dev_visible_gate`; standalone: `dev_visible_gate`.** The better dev prompt still lost ten visible rows: eight winners outside the active map, one other-slot substitution and one tie. Native transfer also failed at 8/16. No held-out inference; these rows cannot establish a writer capacity limit or the cause of the lexical difficulty.

Dev visible complete sets by form: [7, 8] of 16; locked form 1 (zero based). Frozen LFM3-1.7B, BF16 SDPA, block 2, no cache. Tesla T4, 52.445 s for the probe, not per request.

| Arm | Full / 16 | Correct / 64 | Both maps / 32 | Reverse full / 16 | Ties | Other slot | Outside |
|---|---:|---:|---:|---:|---:|---:|---:|
| blank | 0 | 0 | 0 | 0 | 0 | 0 | 64 |
| native | 8 | 55 | 24 | 0 | 1 | 1 | 7 |
| raw | 0 | 0 | 0 | 0 | 2 | 0 | 62 |
| standalone | 6 | 52 | 21 | 0 | 1 | 0 | 11 |
| standalone_wrong | 0 | 0 | 0 | 6 | 1 | 0 | 63 |
| visible | 8 | 54 | 23 | 0 | 1 | 1 | 8 |
| writer | 0 | 29 | 7 | 0 | 3 | 0 | 32 |
| wrong | 0 | 0 | 0 | 0 | 3 | 0 | 61 |

Two visible keys, two hidden values, two maps. A set requires four strict top-1 hits across the whole vocabulary. The matching key and colon are supplied. Wrong arms swap maps and are paired controls, not extra observations. Standalone uses a four-token auxiliary donor per value without the key; native sees the real prefix. Token ID is not frequency. See [preregistration](../../OVERNIGHT_LOG.md) and [receipt](result.json), replay with `python3 -B overnight/strata_replay.py` from repo root.
