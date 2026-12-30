# Relay · four — pass

test complete sets (blank/hard/native/soft/visible/wrong) 0/29/30/29/30/0 of 30; soft exact paths 179/180, paired 89/90, prefix [180, 179, 179, 179]; swapped reversed 29/30 sets, 89/90 pairs.

One complete path was lost on the second lookup, with no later recovery. Hard and soft lost the same path, while visible and native were perfect. The same first-step observations across arms and the swapped suffixes localize the error to use of the bridge, not the initial table.

Each lookup uses a new six-entry table prompt. The first lookup is visible. At each later lookup, soft projects the entire previous distribution through the frozen embedding matrix and B2 writer into a masked query slot. Hard uses the previous top token through the writer; visible consumes it directly. Native gets the gold query activation. Wrong swaps the first bridge across paired histories. No cache reuse or latency claim. A set requires all six full paths, ties fail. Prompt 0 selected on dev. Frozen BF16 SDPA LFM3-1.7B; 435.851 s including setup in probe. See `result.json`, Cycle 11 in `OVERNIGHT_LOG.md` and `overnight/relay_replay.py`.
