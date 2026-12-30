# skip: writer_below_gate

sk05 skip **writer_below_gate** test g=1.0; complete visible/blank/native/raw/base/adjusted/donor/wrong(base,adj,donor) 63/0/63/0/32/32/63/0/0/0 of 64; reversed 32/32/63 of 64; adjusted 209/256 rows vs base 209/256, pairs 87/128.

The dev grid tied at 8/16 sets, 23/32 changed pairs and 54/64 rows for gains 1 and 1.25, so the first candidate (identity) won. This is failure of the selection policy, not a held-out test of amplified skip. The unchanged writer missed 47 rows: 44 outside, two ties and one other slot, against just one miss each for visible, native and separate phrase. No evidence for a gain-only repair here.

Frozen LFM3-1.7B BF16 SDPA, block 2, Tesla T4. Dev visible sets [15, 15]/16 → form 0. Dev (g, complete sets): [(1.0, 8), (0.75, 7), (1.25, 8), (1.5, 7), (2.0, 7)]. Adjusted errors: 44 outside, 1 other-slot, 2 ties. Unrestricted one-token copy, synthetic two-key panels; standalone uses four auxiliary positions per value. Opposite-world swaps are not independent samples. See `OVERNIGHT_LOG.md` cycle 5, `result.json`, `python3 -B overnight/gain_replay.py`.
