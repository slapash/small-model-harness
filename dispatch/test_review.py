import unittest
from pathlib import Path
from reader_review import review
from recheck import load


class TestReview(unittest.TestCase):
    def setUp(self):
        self.data = load(Path('reader/out/predictions.jsonl'))

    def test_gate(self):
        result, _ = review(self.data)
        self.assertFalse(result['pass'])
        self.assertEqual(result['fresh']['spurious_calls'], 22)
        self.assertEqual(result['baselines']['text']['triples'], 16)

    def test_bad_offset(self):
        self.data[0]['alignment']['h_last_name'][0]['prompt_byte_span'][0] += 1
        with self.assertRaises(ValueError):
            review(self.data)

    def test_corrupt_prediction(self):
        self.data[20]['pred'] = 'NONE'
        with self.assertRaises(ValueError):
            review(self.data)

    def test_bad_target(self):
        self.data[-1]['gold_slots'][-1] = 4
        with self.assertRaises(ValueError):
            review(self.data)

    def test_missing_record(self):
        with self.assertRaises(ValueError):
            review(self.data[:-1])
