# Matched query: key — writer_gate

test full visible/native/blank/writer/wrong/short 32/32/0/4/0/32 of 32; writer 211/256 rows, 83/128 pairs, wrong 0/128 original, 4/32 reversed sets and 83/128 reversed pairs. Context-free short donor reversed 32/32 sets. Complete means all eight exact, no ties.

Writer hits by row: [23, 32, 32, 21, 32, 32, 32, 7] (anchor V/U, twin focal/U; repeat with center values exchanged). Y slips 7/21 eligible, fixes/breaks 7/0, one-sided p=0.0078125, replication=False, rescue=False.

Failure is specific to the learned write here: visible, native and short are perfect. Renaming restores focal accuracy but damages the unchanged U foil (21 and 7 correct vs 32 twice). Seven eligible Y slips fall short of the required eight, even though the conditional sign test alone is small. Do not call this a rescue.

One frozen B2 query write, no preceding model decision. Seven-row challenge, not a relay error estimate. Prompt 0 locked on visible dev. Tesla T4, 264.493 s. See `OVERNIGHT_LOG.md` Cycle 12. Replay: `python3 -B overnight/contrast_replay.py`.
