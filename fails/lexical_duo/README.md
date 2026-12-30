# Lexical values: duo — `dev_visible_gate`

Both visible prompts failed on dev (11 and 12 complete sets out of 16). The selected form missed four rows outside the table, not copies of the competing slot. Native also got 60/64 rows; the writer got 46/64 with 15 outside and three ties. That additional gap merits diagnosis but cannot support a held-out claim. No test inference.

Frozen LFM3-1.7B, BF16 SDPA, block 2, Tesla T4. Dev visible complete sets 11/16, 12/16; form 1 locked before any test inference. Dev verdict `visible_gate`. Unrestricted next-token lookup after the assistant key and colon. Two maps and 2 queries each per set. Ties fail. No training or cache.

Dev arm | Complete / 16 | Correct / 64 | Changed both / 32 | Reverse complete | Ties | Other slot | Outside map
---|---:|---:|---:|---:|---:|---:|---:
visible | 12 | 60 | 28 | 0 | 0 | 0 | 4
blank | 0 | 0 | 0 | 0 | 0 | 0 | 64
native | 12 | 60 | 28 | 0 | 0 | 0 | 4
standalone | 12 | 60 | 28 | 0 | 0 | 0 | 4
raw | 0 | 0 | 0 | 0 | 1 | 0 | 63
writer | 4 | 46 | 16 | 0 | 3 | 0 | 15
wrong | 0 | 0 | 0 | 4 | 3 | 0 | 61

Writer by position: [24, 22] out of 32 each. Wrong supplies the other map to the same neutral query. Its reverse count checks source dependence and is not an independent sample. “Outside” is relative to the original map, so expected for many swaps. A visible dictionary lookup is exact by construction and checked during rendering. No advantage over text or unseen-at-fit claim.

[Receipt](result.json) · [preregistration and scope](../../OVERNIGHT_LOG.md) · `python3 -B overnight/lex_replay.py` from repository root.
