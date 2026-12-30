# Hidden query and five hidden values — pass

Held-out test, form 0, 302.281 s. Under `761d369` the prompt's key labels and order remain visible and fixed. Every other varying token is masked in the joint recipient. Each donor is the block-2 state for its own symbol after BOS, independent of the other slots. One unrestricted next token per row; a tie is a miss.

| Arm | All 8 (/32) | Rows (/256) | Both Q (/128) | Both V (/128) | Ties | Q reversed sets | V reversed sets |
|---|---:|---:|---:|---:|---:|---:|---:|
| blank | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| joint | 32 | 256 | 128 | 128 | 0 | 0 | 0 |
| native | 32 | 256 | 128 | 128 | 0 | 0 | 0 |
| other | 0 | 0 | 0 | 0 | 0 | 0 | 32 |
| query_only | 32 | 256 | 128 | 128 | 0 | 0 | 0 |
| values_only | 32 | 256 | 128 | 128 | 0 | 0 | 0 |
| visible | 32 | 256 | 128 | 128 | 0 | 0 | 0 |
| writer | 32 | 256 | 128 | 128 | 0 | 0 | 0 |
| writer_wrong | 0 | 0 | 0 | 0 | 0 | 32 | 0 |
| wrong | 0 | 0 | 0 | 0 | 0 | 32 | 0 |

`wrong` swaps the query alone; `other` exchanges the value vectors alone. Q/V pairs require both answers correct across that change. `query_only` and `values_only` name the hidden part. `native` uses privileged visible-context states; `writer` is the fixed learned comparison. These are correlated rows from synthetic permutations, not free generation or new vocabulary.

Both independent changes redirect the answer on every pair, and the unchanged blank cannot solve any. The learned comparison also solves every row here: no advantage for the short donor is established at this width. This does not distinguish content matching from using a fixed address for each key.

Regrade: `python3 -B overnight/dual_replay.py`. See `result.json` for split, CPU contract, prompt lock, observations and logits.
