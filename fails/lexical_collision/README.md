# Lexical values: collision — `dev_visible_gate`

Both prompts missed the complete-set visible threshold (13/16 each). All six selected visible misses were off-table responses on three unchanged keys, each missed in both maps; every edited pair was correct. The writer got 8/16 edits and 31/48 unchanged pairs right in both worlds, with no strict wrong winner from another slot. This is not evidence that copying a neighbor disrupted the other slots: even the text baseline misses stable values. No test inference.

Frozen LFM3-1.7B, BF16 SDPA, block 2, Tesla T4. Dev visible complete sets 13/16, 13/16; form 0 locked before any test inference. Dev verdict `visible_gate`. Unrestricted next-token lookup after the assistant key and colon. Two maps and 4 queries each per set. Ties fail. No training or cache.

Dev arm | Complete / 16 | Correct / 128 | Changed both / 16 | Reverse complete | Ties | Other slot | Outside map
---|---:|---:|---:|---:|---:|---:|---:
visible | 13 | 122 | 16 | 0 | 0 | 0 | 6
blank | 0 | 0 | 0 | 0 | 0 | 0 | 128
native | 13 | 122 | 16 | 0 | 2 | 0 | 4
standalone | 13 | 122 | 15 | 0 | 0 | 0 | 6
raw | 0 | 6 | 0 | 0 | 4 | 0 | 118
writer | 5 | 86 | 8 | 0 | 1 | 0 | 41
wrong | 0 | 63 | 0 | 5 | 1 | 10 | 54

Writer by position: [21, 22, 18, 25] out of 32 each. Unchanged neighbors both right: 31/48. Wrong supplies the other map to the same neutral query. Its reverse count checks source dependence and is not an independent sample. “Outside” is relative to the original map, so expected for many swaps. A visible dictionary lookup is exact by construction and checked during rendering. No advantage over text or unseen-at-fit claim.

[Receipt](result.json) · [preregistration and scope](../../OVERNIGHT_LOG.md) · `python3 -B overnight/lex_replay.py` from repository root.
