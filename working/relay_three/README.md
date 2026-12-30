# Relay · three — pass

test complete sets (blank/hard/native/soft/visible/wrong) 0/29/30/29/30/0 of 30; soft exact paths 178/180, paired 88/90, prefix [180, 178, 178]; swapped reversed 29/30 sets, 88/90 pairs.

Two bridges pass. Rows 57 and 58 share the same second lookup (token 518). Both soft and hard write paths produce 766 instead of 334 there and the error propagates. Visible and native succeed; a soft-mixture-only explanation does not fit this failure.

Each lookup uses a new six-entry table prompt. The first lookup is visible. At each later lookup, soft projects the entire previous distribution through the frozen embedding matrix and B2 writer into a masked query slot. Hard uses the previous top token through the writer; visible consumes it directly. Native gets the gold query activation. Wrong swaps the first bridge across paired histories. No cache reuse or latency claim. A set requires all six full paths, ties fail. Prompt 0 selected on dev. Frozen BF16 SDPA LFM3-1.7B; 305.992 s including setup in probe. See `result.json`, Cycle 11 in `OVERNIGHT_LOG.md` and `overnight/relay_replay.py`.
