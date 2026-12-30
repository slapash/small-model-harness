# Fully hidden shuffled ten-row table — pass

Held-out test, form 0, 510.606 s. Under `18a93b5` all 21 varying tokens (10 shuffled keys, 10 shuffled values including 2 distractors outside the 8 scored answers per cube, and the query) are masked as ` item` in the joint recipient, with dev and test symbol alphabets strictly disjoint. Each primary donor is the post-block-2 state of `[BOS, token]` independently of all other slots. One unrestricted next token per row; a tie is a miss.

| Arm | All 8 (/32) | Rows (/256) | Q / K / V pairs (/128) | Ties | Q / K / V reversed sets |
|---|---:|---:|---:|---:|---:|
| visible | 32 | 256 | 128 / 128 / 128 | 0 | 0 / 0 / 0 |
| blank | 0 | 0 | 0 / 0 / 0 | 0 | 0 / 0 / 0 |
| native | 32 | 256 | 128 / 128 / 128 | 0 | 0 / 0 / 0 |
| native0 | 32 | 256 | 128 / 128 / 128 | 0 | 0 / 0 / 0 |
| joint (B2 `[BOS,tok]`) | 32 | 256 | 128 / 128 / 128 | 0 | 0 / 0 / 0 |
| qswap / kswap / vswap | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 | **32 / 32 / 32** |
| early (B0 `[BOS,tok]`) | 32 | 256 | 128 / 128 / 128 | 0 | 0 / 0 / 0 |
| early_wrong (K swap) | 0 | 0 | 0 / 0 / 0 | 0 | 0 / **32** / 0 |
| exposed (visible keys, B2 Q+V) | 23 | 247 | 119 / 119 / 119 | 2 | 0 / 0 / 0 |
| writer (learned B2) | 20 | 237 | 109 / 110 / 113 | 5 | 0 / 0 / 0 |
| writer_wrong (K swap) | 0 | 1 | 0 / 0 / 1 | 5 | 0 / 20 / 0 |

All three counterfactual swaps flip 32/32 cubes with zero original pairs preserved. Both zero-parameter `[BOS, token]` donors (block 2 `joint` and block 0 `early`) solve 256/256 rows across 10 shuffled hidden rows, outperforming both the learned B2 writer (20/32) and mixed-manifold `exposed` (23/32).

Regrade: `python3 -B overnight/cube_replay.py` and `python3 -B overnight/cube_audit.py --check`. See `result.json` for split, CPU contract, prompt lock, observations, and logits.
