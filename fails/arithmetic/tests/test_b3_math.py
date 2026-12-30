"""Offline unit tests for LFM3-B3-M-1229: oracle, cheap controls, parser, and incomplete-input rejection."""
import unittest
from dataset import build_donors, build_eval_pairs, flatten_eval_questions, verify_all_exact
from score import parse_final_integer, score_b3


class TestB3DatasetAndOracle(unittest.TestCase):
    def test_exact_arithmetic_and_zero_overlap(self):
        info = verify_all_exact()
        self.assertEqual(info["n_pairs"], 12)
        self.assertEqual(info["n_questions"], 24)
        self.assertIn("heldout_comp_total_pack", info["heldout_families"])
        # Cheap rule must NOT solve all 12 pairs
        self.assertNotEqual(info["cheap_rule_pairs"], "12/12")

    def test_donor_repairs_differ_from_bad_steps(self):
        donors = build_donors()
        for d in donors[:3]:
            self.assertNotEqual(d["answer"], d["bad_answer"])
            self.assertIn(f"FINAL: {d['answer']}", d["clean_solution"])
            self.assertIn(f"FINAL: {d['answer']}", d["repair_solution"])


class TestB3StrictParserAndScorer(unittest.TestCase):
    def test_strict_parser_edge_cases(self):
        # Valid with work
        p = parse_final_integer("Step 1: 4*100=400\nStep 2: ceil(400/65)=7\nFINAL: 7", "stop")
        self.assertTrue(p["syntax_ok"])
        self.assertEqual(p["value"], 7)

        # Cutoff rejected even if FINAL present
        p_cut = parse_final_integer("FINAL: 7", "length")
        self.assertEqual(p_cut["status"], "INVALID")
        self.assertFalse(p_cut["syntax_ok"])

        # Extra FINAL rejected
        p_dup = parse_final_integer("FINAL: 6\nWait no.\nFINAL: 7", "stop")
        self.assertEqual(p_dup["status"], "INVALID")
        self.assertEqual(p_dup["reason"], "multiple_final_lines")

        # Trailing prose rejected
        p_tr = parse_final_integer("FINAL: 7\nHope this helps!", "stop")
        self.assertEqual(p_tr["status"], "INVALID")
        self.assertEqual(p_tr["reason"], "trailing_prose_after_final")

        # Malformed FINAL rejected
        p_mal = parse_final_integer("FINAL: 7 strips", "stop")
        self.assertEqual(p_mal["status"], "INVALID")

        # Abstention separated from INVALID
        p_abs = parse_final_integer("I cannot determine the exact integer from this.", "stop")
        self.assertEqual(p_abs["status"], "ABSTENTION")

    def test_incomplete_and_duplicate_records_rejected(self):
        pairs = build_eval_pairs()
        _, keys = flatten_eval_questions(pairs)
        # Incomplete input must raise ValueError
        with self.assertRaises(ValueError):
            score_b3([{"arm": "A", "case_id": "P01_w0", "raw_response": "FINAL: 7", "finish_reason": "stop"}], keys, require_complete=True)

        # Duplicate record must raise ValueError
        dup_rows = [
            {"arm": "A", "case_id": "P01_w0", "raw_response": "FINAL: 7", "finish_reason": "stop"},
            {"arm": "A", "case_id": "P01_w0", "raw_response": "FINAL: 7", "finish_reason": "stop"},
        ]
        with self.assertRaises(ValueError):
            score_b3(dup_rows, keys, require_complete=True)


if __name__ == "__main__":
    unittest.main()
