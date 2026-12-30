# Four hidden lexical values — edit

ed07 edit **pass** (test), visible/blank/native/learned/phrase/BOS 62/0/63/26/64/62 of 64; BOS 509/512 rows, 63/64 changed pairs, 191/192 stable; swapped 0/64 forward, 62/64 reverse.

The short donor tracked 63/64 edits and preserved 191/192 unchanged pairs in both maps. All three errors were outside-table predictions at the third key; the longer phrase donor got all 512 rows. This is fresh recomputation, not an in-place memory update.

One short donor per distinct payload: `[BOS, value]` through the first three frozen blocks; write its final vector into the neutral slot at block 2. Each set requires eight unique top-1 decisions, four visible keys in each of two maps; ties fail. Keys and answer prefixes are supplied. No cache or training. Dev selected form 0, lock `f3b2f02d06c80bcabfacd01ff0e2bf8406380fa8899650ed7f2935df58906e14`. Changed and stable pairs require both answers correct; reverse sets use the opposite map.

| Arm | Sets / 64 | Rows / 512 | Changed / 64 | Stable (n=192) | Reverse sets | Ties |
|---|---:|---:|---:|---:|---:|---:|
| blank | 0 | 0 | 0 | 0 | 0 | 0 |
| native | 63 | 511 | 63 | 192 | 0 | 0 |
| raw | 0 | 11 | 0 | 3 | 0 | 14 |
| short | 62 | 509 | 63 | 191 | 0 | 0 |
| short_wrong | 0 | 382 | 0 | 191 | 62 | 0 |
| standalone | 64 | 512 | 64 | 192 | 0 | 0 |
| standalone_wrong | 0 | 384 | 0 | 192 | 64 | 0 |
| visible | 62 | 510 | 63 | 191 | 0 | 0 |
| writer | 26 | 434 | 45 | 160 | 0 | 4 |
| wrong | 0 | 327 | 0 | 160 | 26 | 4 |

320 short encodings, max B2 difference 0.0 against full forward, 0 downstream calls in early exit. Tesla T4, 403.792 s including reference checks. Not a latency comparison, open-ended generation, or a claim about training-set novelty. See `OVERNIGHT_LOG.md` cycle 7; `python3 -B overnight/quad_replay.py` checks the receipt.
