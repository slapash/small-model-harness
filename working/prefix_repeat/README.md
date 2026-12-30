# Frozen value encoder — repeat

rp06 repeat **pass** (test), visible/blank/native/learned/phrase/short 61/0/61/36/60/63 of 64; candidate 255/256 rows, wrong 0/64, reversed 63/64; B2 max Δ 0.0.

Donor: three ` item` tokens then value (no BOS). The first three frozen blocks encode a single value independently of all keys and queries. Its final position replaces the block-2 state of the visible neutral placeholder. No training, decoding restriction or cache. The receiver has a BOS in every arm. Receiver form 1 was selected on dev, lock `f0672c64c3e76e333232bdd344c03b605608f36ec5b69cfa8fffd3d8e8310d69`. Four unrestricted decisions per set: two visible keys in two worlds with disjoint values. Ties fail. Reverse counts use the opposite world's targets.

| Arm | All four / 64 | Rows / 256 | Reverse sets | Ties |
|---|---:|---:|---:|---:|
| blank | 0 | 0 | 0 | 0 |
| native | 61 | 253 | 0 | 0 |
| raw | 0 | 9 | 0 | 7 |
| short | 63 | 255 | 0 | 0 |
| short_wrong | 0 | 0 | 63 | 0 |
| standalone | 60 | 252 | 0 | 0 |
| standalone_wrong | 0 | 0 | 60 | 0 |
| visible | 61 | 253 | 0 | 1 |
| writer | 36 | 223 | 0 | 0 |
| wrong | 0 | 0 | 36 | 0 |

A repeated neutral token, at the same donor length as the phrase, sufficed here. The only miss (59125 → 41121) was outside the map; the phrase missed it too and the two positive controls were not both correct. The result does not establish that all prefixes work, or that this one is better than the phrase.

Early exit: 256 encodings, 0 downstream calls, 8 full reference batches. This tests parity at block 2, not faster inference. Tesla T4, 227.608 s including preflight and reference work inside the probe. No evidence for unseen training vocabulary or free-form answers. See `OVERNIGHT_LOG.md` cycle 6 for gates; replay from the repo with `python3 -B overnight/prefix_replay.py`.
