import unittest
from gain_audit import threshold, choose


class CalibrationCheck(unittest.TestCase):
    def test_threshold_order_and_paired_minimum(self):
        b = dict(sets=64, full=54, correct=244)
        self.assertEqual(threshold('native_gate', b, b), 'native_gate')
        self.assertEqual(threshold('pass', b, dict(full=57, correct=250)), 'insufficient_gain')
        self.assertEqual(threshold('pass', b, dict(full=58, correct=243)), 'insufficient_gain')
        self.assertEqual(threshold('pass', b, dict(full=58, correct=244)), 'pass')

    def test_dev_tiebreak_and_order(self):
        rows = [dict(g=g, direct=dict(stats=dict(full=11, changed_both=24, correct=54)))
                for g in [1, .75, 1.25, 1.5, 2]]
        self.assertIs(choose(rows), rows[0])
        rows[2]['direct']['stats']['correct'] = 55
        self.assertIs(choose(rows), rows[2])
        rows[3]['direct']['stats']['changed_both'] = 25
        self.assertIs(choose(rows), rows[3])
        rows[4]['direct']['stats']['full'] = 12
        self.assertIs(choose(rows), rows[4])
        with self.assertRaises(AssertionError):
            choose(list(reversed(rows)))
