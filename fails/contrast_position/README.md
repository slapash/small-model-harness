# Matched query: position — writer_gate

test full visible/native/blank/writer/wrong/short 32/32/0/0/0/32 of 32; writer 216/256 rows, 88/128 pairs, wrong 0/128 original, 0/32 reversed sets and 88/128 reversed pairs. Context-free short donor reversed 32/32 sets. Complete means all eight exact, no ties.

Writer hits by row: [24, 32, 32, 32, 32, 32, 32, 0] (anchor V/U, twin focal/U; repeat with center values exchanged). Y slips 8/32 eligible, fixes/breaks 8/0, one-sided p=0.00390625, replication=True, rescue=True.

Moving the intact V record to the first row rescued all eight focal errors under YA, meeting the narrow prediction. But on the reversed center the moved-table U foil dropped from 32/32 to 0/32: the intervention trades errors rather than fixing lookup. Perfect text, native and short donors localize this failure to the learned query representation in context, not to inability to read the table. Order and adjacency change together.

One frozen B2 query write, no preceding model decision. Seven-row challenge, not a relay error estimate. Prompt 0 locked on visible dev. Tesla T4, 225.374 s. See `OVERNIGHT_LOG.md` Cycle 12. Replay: `python3 -B overnight/contrast_replay.py`.
