# Four hidden lexical values — independent

in07 independent **pass** (test), visible/blank/native/learned/phrase/BOS 62/0/61/17/59/60 of 64; BOS 506/512 rows, 250/256 changed pairs; swapped 0/64 forward, 60/64 reverse.

All eight targets in a set are distinct. Six errors cost four complete sets: one tie, one other slot and four predictions outside the current map. The learned writer missed far more rows; the phrase donor matched the short donor on row count. No inference of superiority to that donor.

One short donor per distinct payload: `[BOS, value]` through the first three frozen blocks; write its final vector into the neutral slot at block 2. Each set requires eight unique top-1 decisions, four visible keys in each of two maps; ties fail. Keys and answer prefixes are supplied. No cache or training. Dev selected form 0, lock `441ddf957a959c1b6e9d5c86151bc411a966859014ee19a36c9dececaa29b0aa`. Changed and stable pairs require both answers correct; reverse sets use the opposite map.

| Arm | Sets / 64 | Rows / 512 | Changed / 256 | Stable (n=0) | Reverse sets | Ties |
|---|---:|---:|---:|---:|---:|---:|
| blank | 0 | 0 | 0 | 0 | 0 | 0 |
| native | 61 | 509 | 253 | 0 | 0 | 0 |
| raw | 0 | 10 | 0 | 0 | 0 | 14 |
| short | 60 | 506 | 250 | 0 | 0 | 1 |
| short_wrong | 0 | 0 | 0 | 0 | 60 | 1 |
| standalone | 59 | 506 | 250 | 0 | 0 | 0 |
| standalone_wrong | 0 | 0 | 0 | 0 | 59 | 0 |
| visible | 62 | 509 | 253 | 0 | 0 | 0 |
| writer | 17 | 436 | 183 | 0 | 0 | 5 |
| wrong | 0 | 0 | 0 | 0 | 17 | 5 |

512 short encodings, max B2 difference 0.0 against full forward, 0 downstream calls in early exit. Tesla T4, 477.786 s including reference checks. Not a latency comparison, open-ended generation, or a claim about training-set novelty. See `OVERNIGHT_LOG.md` cycle 7; `python3 -B overnight/quad_replay.py` checks the receipt.
