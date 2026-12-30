# Relay · two — pass

test complete sets (blank/hard/native/soft/visible/wrong) 0/30/30/30/30/0 of 30; soft exact paths 180/180, paired 90/90, prefix [180, 180]; swapped reversed 30/30 sets, 90/90 pairs.

One continuous bridge preserves every tested path and reverses under the paired intervention. Greedy token forwarding also solves all paths; no benefit over that simpler alternative is established.

Each lookup uses a new six-entry table prompt. The first lookup is visible. At each later lookup, soft projects the entire previous distribution through the frozen embedding matrix and B2 writer into a masked query slot. Hard uses the previous top token through the writer; visible consumes it directly. Native gets the gold query activation. Wrong swaps the first bridge across paired histories. No cache reuse or latency claim. A set requires all six full paths, ties fail. Prompt 0 selected on dev. Frozen BF16 SDPA LFM3-1.7B; 233.111 s including setup in probe. See `result.json`, Cycle 11 in `OVERNIGHT_LOG.md` and `overnight/relay_replay.py`.
