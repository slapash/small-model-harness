# Fully hidden shuffled eight-row table — pass

Held-out test, form 0, 481.202 s. Under `18a93b5` all 17 varying tokens (8 shuffled keys, 8 shuffled values, and the query) are masked as ` item` in the joint recipient, with dev (`a–j`/`K–T`) and test (`k–t`/`A–J`) symbol alphabets strictly disjoint. Each primary donor is the post-block-2 state of `[BOS, token]` independently of all other slots. One unrestricted next token per row; a tie is a miss.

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
| exposed (visible keys, B2 Q+V) | 28 | 252 | 124 / 124 / 124 | 0 | 0 / 0 / 0 |
| writer (learned B2) | 15 | 226 | 99 / 100 / 105 | 5 | 0 / 0 / 0 |
| writer_wrong (K swap) | 0 | 3 | 0 / 0 / 1 | 5 | 0 / 15 / 0 |

All three independent counterfactual axes (query, key order, value order) flip 32/32 complete cubes cleanly, ruling out fixed-position shortcuts. Both zero-parameter `[BOS, token]` donors (block 2 `joint` and block 0 `early`) solve 256/256 rows, outperforming both the 590K learned writer (15/32) and mixed-manifold `exposed` (28/32).

Regrade: `python3 -B overnight/cube_replay.py` and `python3 -B overnight/cube_audit.py --check`. See `result.json` for split, CPU contract, prompt lock, observations, and logits.
