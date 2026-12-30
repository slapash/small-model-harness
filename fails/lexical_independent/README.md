# Lexical values: independent — `dev_visible_gate`

Both visible dev forms completed 8/16 sets. The chosen one got 117/128 rows (10 outside, one tie, no competing slot); native got 116 and standalone 115. Fragment completion occurs even with text, e.g. exposi → expose. Writer got 96/128 with 31 outside and one tie, not a pattern of selecting another key. No prompt cleared the gate, so no held-out writer or capacity claim.

Frozen LFM3-1.7B, BF16 SDPA, block 2, Tesla T4. Dev visible complete sets 8/16, 8/16; form 0 locked before any test inference. Dev verdict `visible_gate`. Unrestricted next-token lookup after the assistant key and colon. Two maps and 4 queries each per set. Ties fail. No training or cache.

Dev arm | Complete / 16 | Correct / 128 | Changed both / 64 | Reverse complete | Ties | Other slot | Outside map
---|---:|---:|---:|---:|---:|---:|---:
visible | 8 | 117 | 53 | 0 | 1 | 0 | 10
blank | 0 | 0 | 0 | 0 | 0 | 0 | 128
native | 8 | 116 | 52 | 0 | 0 | 0 | 12
standalone | 8 | 115 | 51 | 0 | 0 | 0 | 13
raw | 0 | 4 | 0 | 0 | 2 | 0 | 122
writer | 4 | 96 | 38 | 0 | 1 | 0 | 31
wrong | 0 | 0 | 0 | 4 | 1 | 0 | 127

Writer by position: [21, 26, 26, 23] out of 32 each. Wrong supplies the other map to the same neutral query. Its reverse count checks source dependence and is not an independent sample. “Outside” is relative to the original map, so expected for many swaps. A visible dictionary lookup is exact by construction and checked during rendering. No advantage over text or unseen-at-fit claim.

[Receipt](result.json) · [preregistration and scope](../../OVERNIGHT_LOG.md) · `python3 -B overnight/lex_replay.py` from repository root.
