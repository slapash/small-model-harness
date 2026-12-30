# Four hidden lexical values — collision

co07 collision **pass** (test), visible/blank/native/learned/phrase/BOS 61/0/59/36/60/56 of 64; BOS 496/512 rows, 62/64 changed pairs, 184/192 stable; swapped 0/64 forward, 56/64 reverse.

The short donor cleared the stable-pair gate by one pair (184/192; 183 would fail). Of 16 row errors, 12 left the table, three selected a different slot and one tied; the longer phrase donor solved four more complete sets.

One short donor per distinct payload: `[BOS, value]` through the first three frozen blocks; write its final vector into the neutral slot at block 2. Each set requires eight unique top-1 decisions, four visible keys in each of two maps; ties fail. Keys and answer prefixes are supplied. No cache or training. Dev selected form 0, lock `7b6677c9382d496c91806f19a509d7d7e6f69098b9df012b0667a22501b6ed21`. Changed and stable pairs require both answers correct; reverse sets use the opposite map.

| Arm | Sets / 64 | Rows / 512 | Changed / 64 | Stable (n=192) | Reverse sets | Ties |
|---|---:|---:|---:|---:|---:|---:|
| blank | 0 | 0 | 0 | 0 | 0 | 0 |
| native | 59 | 505 | 63 | 187 | 0 | 2 |
| raw | 0 | 6 | 0 | 3 | 0 | 13 |
| short | 56 | 496 | 62 | 184 | 0 | 1 |
| short_wrong | 0 | 370 | 0 | 184 | 56 | 1 |
| standalone | 60 | 505 | 62 | 189 | 0 | 2 |
| standalone_wrong | 0 | 379 | 0 | 189 | 60 | 2 |
| visible | 61 | 508 | 63 | 190 | 0 | 0 |
| writer | 36 | 452 | 50 | 165 | 0 | 5 |
| wrong | 0 | 339 | 0 | 165 | 36 | 5 |

256 short encodings, max B2 difference 0.0 against full forward, 0 downstream calls in early exit. Tesla T4, 401.991 s including reference checks. Not a latency comparison, open-ended generation, or a claim about training-set novelty. See `OVERNIGHT_LOG.md` cycle 7; `python3 -B overnight/quad_replay.py` checks the receipt.
