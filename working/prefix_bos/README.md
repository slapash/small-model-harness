# Frozen value encoder — bos

bo06 bos **pass** (test), visible/blank/native/learned/phrase/short 63/0/62/34/62/60 of 64; candidate 251/256 rows, wrong 0/64, reversed 60/64; B2 max Δ 0.0.

Donor: BOS then value. The first three frozen blocks encode a single value independently of all keys and queries. Its final position replaces the block-2 state of the visible neutral placeholder. No training, decoding restriction or cache. The receiver has a BOS in every arm. Receiver form 0 was selected on dev, lock `57d4c19629ecbf39feb4614674c9c4ac3b3f6e7638cd841aa99a67e80c224915`. Four unrestricted decisions per set: two visible keys in two worlds with disjoint values. Ties fail. Reverse counts use the opposite world's targets.

| Arm | All four / 64 | Rows / 256 | Reverse sets | Ties |
|---|---:|---:|---:|---:|
| blank | 0 | 0 | 0 | 0 |
| native | 62 | 254 | 0 | 1 |
| raw | 0 | 6 | 0 | 6 |
| short | 60 | 251 | 0 | 1 |
| short_wrong | 0 | 0 | 60 | 1 |
| standalone | 62 | 254 | 0 | 1 |
| standalone_wrong | 0 | 0 | 62 | 1 |
| visible | 63 | 255 | 0 | 0 |
| writer | 34 | 220 | 0 | 2 |
| wrong | 0 | 0 | 34 | 2 |

The frozen three-block [BOS, value] donor clears the gate: 26 more complete sets and 31 more decisions than the learned writer. Four out-of-map winners and one tie remain; three misses occurred with both controls correct. The four-token reference recovered three of the five. This is not equivalence to the reference, an isolated effect of BOS versus position, or a speed measurement.

Early exit: 256 encodings, 0 downstream calls, 8 full reference batches. This tests parity at block 2, not faster inference. Tesla T4, 198.683 s including preflight and reference work inside the probe. No evidence for unseen training vocabulary or free-form answers. See `OVERNIGHT_LOG.md` cycle 6 for gates; replay from the repo with `python3 -B overnight/prefix_replay.py`.
