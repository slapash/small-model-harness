"""Unit tests for the native-slot lookup circuit panel and offline replay."""

import unittest
from panel import KEY, counts, pattern, quartets, trials
from replay import replay_all


class SlotCircuitTests(unittest.TestCase):
    def test_panel_structure(self):
        lookup = trials("lookup")
        check = trials("check")
        self.assertEqual(len(KEY), 16)
        self.assertEqual(len(lookup), 256)
        self.assertEqual(len(check), 256)
        self.assertEqual(len(quartets(lookup)), 32)
        perfect = counts(lookup, [r["gold"] for r in lookup])
        self.assertEqual((perfect["both"], perfect["complete"], perfect["override"]), (64, 32, 64))

    def test_pattern_codes(self):
        lookup = trials("lookup")
        gold = [r["gold"] for r in lookup]
        # 101 = follows donor name (flips on XOR 1 and XOR 9, not XOR 8)
        t1 = [gold[i ^ 1] for i in range(256)]
        t8 = [gold[i] for i in range(256)]
        t9 = [gold[i ^ 1] for i in range(256)]
        self.assertEqual(pattern(lookup, gold, [t1, t8, t9]), {"101": 128})

    def test_replay_matches_recorded_findings(self):
        out = replay_all()
        fl = out["frozen"]["lookup"]
        self.assertEqual(fl["scores"]["visible"]["both"], 61)
        self.assertEqual(fl["scores"]["slot2"]["both"], 60)
        self.assertEqual(fl["scores"]["slot2"]["complete"], 28)
        self.assertEqual(fl["scores"]["bank"]["both"], 0)
        self.assertEqual(fl["scores"]["dictionary"]["both"], 9)
        self.assertEqual(fl["dict_read_sensitive"], 32)
        # Circuit milestones on frozen lookup (112 eligible rows across 28 complete quartets)
        self.assertEqual(fl["eligible"], 112)
        self.assertEqual(fl["flip"]["arg3"], 112)
        self.assertEqual(fl["flip"]["arg6"], 104)
        self.assertEqual(fl["flip"]["arg9"], 9)
        self.assertEqual(fl["patterns"]["13"].get("101"), 49)
        self.assertEqual(fl["patterns"]["13"].get("110", 0), 0)
        self.assertEqual(fl["flip"]["att14"], 72)
        self.assertEqual(fl["flip"]["att22"], 48)
        self.assertEqual(fl["patterns"]["22"].get("110"), 112)
        # Zero-shot transfer to unseen Y/N check operation once visible baseline passes (text17 & mixed17)
        self.assertEqual(out["text17"]["lookup"]["scores"]["slot2"]["both"], 64)
        self.assertEqual(out["text17"]["check"]["scores"]["visible"]["both"], 59)
        self.assertEqual(out["text17"]["check"]["scores"]["slot2"]["both"], 56)
        self.assertEqual(out["mixed17"]["lookup"]["scores"]["slot2"]["both"], 64)
        self.assertEqual(out["mixed17"]["check"]["scores"]["visible"]["both"], 59)
        self.assertEqual(out["mixed17"]["check"]["scores"]["slot2"]["both"], 60)


if __name__ == "__main__":
    unittest.main()
