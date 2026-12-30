import unittest
from fork_grade import compare, passes, ranges


class ForkTests(unittest.TestCase):
    def test_ties_invalid(self):
        x = [[7, 2, 1], [4, 2, 1], [6, 2, 2], [8, 4, 4]]
        y = [[7, 2, 2], [5, 2, 1], [6, 2, 2], [3, 4, 4]]
        s = compare(x, y, [1, 2, 0, .5])
        self.assertEqual((s['same'], s['same_id'], s['linf']), (2, 2, 2))
        self.assertEqual(s['mismatches'], [0, 1])
        for bad in ([], [1, 0, 0, -1], [0, 0, 1, float('nan')]):
            with self.assertRaises(AssertionError):
                compare(x, y, bad)

    def test_floor(self):
        self.assertTrue(passes(dict(n=512, same=507)))
        self.assertFalse(passes(dict(n=512, same=506)))

    def test_offsets(self):
        for kind, cuts in [('fork', (0, 48)), ('chunk', (0, 29)), ('replay', (13, 48))]:
            self.assertEqual(ranges(kind, [13, 18, 23, 28], 50), cuts)
        with self.assertRaises(AssertionError):
            ranges('fork', [1, 3, 6, 8], 10)
