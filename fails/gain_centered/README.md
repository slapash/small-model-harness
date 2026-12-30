# centered: writer_below_gate

ce05 centered **writer_below_gate** test g=1.0; complete visible/blank/native/raw/base/adjusted/donor/wrong(base,adj,donor) 62/0/62/0/31/31/60/0/0/0 of 64; reversed 31/31/60 of 64; adjusted 213/256 rows vs base 213/256, pairs 88/128.

Dev selected identity, so this is a failure of the centered calibration policy, not a held-out test of amplification. The unchanged writer missed 43 rows (39 outside, four ties, no other-slot hits) while visible and native each missed two. Independent four-token donors passed, isolating substantial headroom at the same write site.

Frozen LFM3-1.7B BF16 SDPA, block 2, Tesla T4. Dev visible sets [16, 16]/16 → form 0. Dev (g, complete sets): [(1.0, 10), (0.75, 5), (1.25, 9), (1.5, 9), (2.0, 10)]. Adjusted errors: 39 outside, 0 other-slot, 4 ties. Unrestricted one-token copy, synthetic two-key panels; standalone uses four auxiliary positions per value. Opposite-world swaps are not independent samples. See `OVERNIGHT_LOG.md` cycle 5, `result.json`, `python3 -B overnight/gain_replay.py`.
