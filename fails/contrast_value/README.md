# Matched query: value — writer_gate

test full visible/native/blank/writer/wrong/short 32/32/0/19/0/32 of 32; writer 243/256 rows, 115/128 pairs, wrong 0/128 original, 19/32 reversed sets and 115/128 reversed pairs. Context-free short donor reversed 32/32 sets. Complete means all eight exact, no ties.

Writer hits by row: [19, 32, 32, 32, 32, 32, 32, 32] (anchor V/U, twin focal/U; repeat with center values exchanged). Y slips 13/32 eligible, fixes/breaks 13/0, one-sided p=0.00012207, replication=True, rescue=True.

All 13 writer errors were Y instead of A at the anchor V. Exchanging A and B fixed each one and broke none on the matched cases. This meets the conditional prediction but changes the distractor too and is not a general writer repair. All controls except the learned reversal hit their targets; the independent short donor had no such failures.

One frozen B2 query write, no preceding model decision. Seven-row challenge, not a relay error estimate. Prompt 0 locked on visible dev. Tesla T4, 225.296 s. See `OVERNIGHT_LOG.md` Cycle 12. Replay: `python3 -B overnight/contrast_replay.py`.
