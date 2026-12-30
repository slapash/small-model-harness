# whole: writer_below_gate

wh05 whole **writer_below_gate** test g=1.25; complete visible/blank/native/raw/base/adjusted/donor/wrong(base,adj,donor) 63/0/62/0/31/36/64/0/0/0 of 64; reversed 31/36/64 of 64; adjusted 223/256 rows vs base 215/256, pairs 98/128.

Whole-vector scaling improved the paired score by five sets but failed the absolute gate. Of 33 remaining misses, 30 went outside the map and three tied; none selected the other slot. All four-token standalone donors worked, so global amplitude alone did not recover token identity on this panel.

Frozen LFM3-1.7B BF16 SDPA, block 2, Tesla T4. Dev visible sets [16, 16]/16 → form 0. Dev (g, complete sets): [(1.0, 7), (0.75, 5), (1.25, 7), (1.5, 7), (2.0, 6)]. Adjusted errors: 30 outside, 0 other-slot, 3 ties. Unrestricted one-token copy, synthetic two-key panels; standalone uses four auxiliary positions per value. Opposite-world swaps are not independent samples. See `OVERNIGHT_LOG.md` cycle 5, `result.json`, `python3 -B overnight/gain_replay.py`.
