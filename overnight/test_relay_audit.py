import unittest
from relay_audit import measure, inspect_split


class TestAudit(unittest.TestCase):
    def test_recovery_and_tie(self):
        gold = [[1,2,3]]*6
        rows = [[[j, 4, 3] for j in row] for row in gold]
        rows[0][1][0] = 7
        rows[3][0][1] = 3
        stats, wins = measure(gold, rows)
        self.assertEqual(stats['prefix'], [5,4,4])
        self.assertEqual(stats['recovered'], 2)
        self.assertEqual(stats['both'], 1)
        self.assertEqual(stats['full'], 0)
        self.assertEqual(sum(wins), 4)

    def test_swap_is_not_just_a_count(self):
        import copy
        import json
        from pathlib import Path
        d = json.loads((Path(__file__).resolve().parents[1]/'working/relay_two/result.json').read_text())
        altered = copy.deepcopy(d['test'])
        altered['wrong']['obs'][0][1][1] += 1
        with self.assertRaises(AssertionError):
            inspect_split(d['panels']['test'], altered)
