# Lexical value transport: early token IDs

**test — learned writer: `writer_below_gate`; standalone: `pass`.** Visible and native qualify, but the learned writer fails the complete-set gate. All 19 learned errors are outside the current map, not selections of the other key’s value. A key-independent native vector clears both the accuracy and swap gates.

Dev visible complete sets by form: [16, 16] of 16; locked form 0 (zero based). Frozen LFM3-1.7B, BF16 SDPA, block 2, no cache. Tesla T4, 170.67 s for the probe, not per request.

| Arm | Full / 64 | Correct / 256 | Both maps / 128 | Reverse full / 64 | Ties | Other slot | Outside |
|---|---:|---:|---:|---:|---:|---:|---:|
| blank | 0 | 0 | 0 | 0 | 0 | 0 | 256 |
| native | 64 | 256 | 128 | 0 | 0 | 0 | 0 |
| raw | 0 | 34 | 5 | 0 | 5 | 0 | 217 |
| standalone | 63 | 255 | 127 | 0 | 0 | 0 | 1 |
| standalone_wrong | 0 | 0 | 0 | 63 | 0 | 0 | 256 |
| visible | 63 | 255 | 127 | 0 | 0 | 0 | 1 |
| writer | 48 | 237 | 111 | 0 | 0 | 0 | 19 |
| wrong | 0 | 0 | 0 | 48 | 0 | 0 | 256 |

Two visible keys, two hidden values, two maps. A set requires four strict top-1 hits across the whole vocabulary. The matching key and colon are supplied. Wrong arms swap maps and are paired controls, not extra observations. Standalone uses a four-token auxiliary donor per value without the key; native sees the real prefix. Token ID is not frequency. See [preregistration](../../OVERNIGHT_LOG.md) and [receipt](result.json), replay with `python3 -B overnight/strata_replay.py` from repo root.
