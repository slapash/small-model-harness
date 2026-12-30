# Lexical value transport: middle token IDs

**test — learned writer: `writer_below_gate`; standalone: `pass`.** The text and native controls both qualify. All 33 wrong writer outputs fall outside the active map, not on its other key. An isolated native state recovers 63 complete sets with matching reversals; the failure is specific to the learned representation here, not a two-slot capacity ceiling.

Dev visible complete sets by form: [16, 15] of 16; locked form 0 (zero based). Frozen LFM3-1.7B, BF16 SDPA, block 2, no cache. Tesla T4, 143.443 s for the probe, not per request.

| Arm | Full / 64 | Correct / 256 | Both maps / 128 | Reverse full / 64 | Ties | Other slot | Outside |
|---|---:|---:|---:|---:|---:|---:|---:|
| blank | 0 | 0 | 0 | 0 | 0 | 0 | 256 |
| native | 63 | 255 | 127 | 0 | 0 | 0 | 1 |
| raw | 0 | 10 | 0 | 0 | 10 | 0 | 236 |
| standalone | 63 | 255 | 127 | 0 | 0 | 0 | 1 |
| standalone_wrong | 0 | 0 | 0 | 63 | 0 | 0 | 256 |
| visible | 63 | 255 | 127 | 0 | 0 | 0 | 1 |
| writer | 40 | 223 | 96 | 0 | 0 | 0 | 33 |
| wrong | 0 | 0 | 0 | 40 | 0 | 0 | 256 |

Two visible keys, two hidden values, two maps. A set requires four strict top-1 hits across the whole vocabulary. The matching key and colon are supplied. Wrong arms swap maps and are paired controls, not extra observations. Standalone uses a four-token auxiliary donor per value without the key; native sees the real prefix. Token ID is not frequency. See [preregistration](../../OVERNIGHT_LOG.md) and [receipt](result.json), replay with `python3 -B overnight/strata_replay.py` from repo root.
