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
        self.assertEqual(out["edge_same_suffix_1slot_vs_sufonly_vs_2slot"], [101, 0, 128])
        self.assertEqual(out["edge_check2_nl_vis_nat_wr_of_64"], [63, 61, 54])
        self.assertEqual(out["edge_cached_echo_and_tok_matches"], [8, 95, 94])
        self.assertEqual(out["edge_chain_oracle_writer_stage2"], 0)
        self.assertEqual(out["edge_print_var_vis_nat_wr_of_32"], [24, 18, 0])
        self.assertEqual(out["universal_chain_b0_soft_and_b2_hard_soft"], [127, 128, 125])
        self.assertEqual(out["universal_code_print_vis_b0_b2_of_32"], [31, 28, 29])


if __name__ == "__main__":
    unittest.main()
