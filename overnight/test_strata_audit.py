import unittest
from strata_audit import classify, bound, dev_open


class AuditTests(unittest.TestCase):
    def test_strict_thresholds(self):
        text = dict(full=58, sets=64, changed_both=116, changed=128)
        self.assertTrue(dev_open(text))
        self.assertFalse(dev_open(dict(text, changed_both=115)))
        good = dict(text, full=55)
        swapped = dict(good, reverse_full=55, changed_both=0)
        self.assertEqual(classify(text, text, good, swapped), 'pass')
        self.assertEqual(classify(text, text, good, dict(swapped, changed_both=1)), 'reversal_gate')
        self.assertEqual(classify(text, text, dict(good, full=54), swapped), 'writer_below_gate')
        self.assertEqual(classify(text, good, good, swapped), 'native_gate')

    def test_inclusive_lower_only(self):
        p = [dict(values=[[20000, 50000], [30000, 59999]])]
        bound(p, 20000, 60000)
        with self.assertRaises(AssertionError):
            bound(p, 20000, 59999)
