"""Unit tests for the open-vocabulary native-slot writer summary replay."""

import unittest
from replay import replay


class NativeSlotWriterTests(unittest.TestCase):
    def test_replay_invariants(self):
        out = replay()
        self.assertEqual(out["check_2_fresh_pairs_of_64"], 64)
        self.assertEqual(out["stage2_16_dev_of_8"], 8)
        self.assertEqual(out["writer_params"], 589920)
        self.assertEqual(out["one_tok_writer_vs_raw_of_128"], [128, 36])
        self.assertEqual(out["two_tok_1slot_writer_vs_raw_of_128"], [121, 28])
        self.assertEqual(out["two_tok_2slot_writer_vs_raw_of_128"], [128, 21])
        self.assertEqual(out["id_1tok_group16_open24k_vocab"], [62, 43, 64])
        self.assertEqual(out["id_2tok_group16_open24k_span16k_vocab"], [33, 0, 15, 64])


if __name__ == "__main__":
    unittest.main()
