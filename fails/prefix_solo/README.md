# Frozen value encoder — solo

so06 solo **writer_below_gate** (test), visible/blank/native/learned/phrase/short 61/0/61/25/63/47 of 64; candidate 237/256 rows, wrong 0/64, reversed 47/64; B2 max Δ 0.0.

Donor: value only (no BOS). The first three frozen blocks encode a single value independently of all keys and queries. Its final position replaces the block-2 state of the visible neutral placeholder. No training, decoding restriction or cache. The receiver has a BOS in every arm. Receiver form 0 was selected on dev, lock `1090cce52b233c71d598ca36ae47ad564875031b6f1acad018952ca5cc38e75b`. Four unrestricted decisions per set: two visible keys in two worlds with disjoint values. Ties fail. Reverse counts use the opposite world's targets.

| Arm | All four / 64 | Rows / 256 | Reverse sets | Ties |
|---|---:|---:|---:|---:|
| blank | 0 | 0 | 0 | 0 |
| native | 61 | 253 | 0 | 0 |
| raw | 0 | 3 | 0 | 8 |
| short | 47 | 237 | 0 | 0 |
| short_wrong | 0 | 0 | 47 | 0 |
| standalone | 63 | 255 | 0 | 1 |
| standalone_wrong | 0 | 0 | 63 | 1 |
| visible | 61 | 253 | 0 | 0 |
| writer | 25 | 203 | 0 | 1 |
| wrong | 0 | 0 | 25 | 1 |

A single isolated token improved on the learned writer but missed the 85% complete-set gate. All 19 misses were out-of-map winners, not cross-slot copies or ties. The matched four-token phrase missed just one decision. The input context matters on this panel; exact B2 parity rules out early exit as the explanation. The difference does not isolate first-position behavior from prefix content.

Early exit: 256 encodings, 0 downstream calls, 8 full reference batches. This tests parity at block 2, not faster inference. Tesla T4, 220.323 s including preflight and reference work inside the probe. No evidence for unseen training vocabulary or free-form answers. See `OVERNIGHT_LOG.md` cycle 6 for gates; replay from the repo with `python3 -B overnight/prefix_replay.py`.
