import unittest
from tables import worlds, count, validate


class TestTables(unittest.TestCase):
    def test_counterfactual(self):
        for exp in ('pair', 'quartet', 'edit'):
            panel = worlds(exp, list('abcdefghijklmnop'))
            validate(exp, panel)
            for row in panel:
                a, b = row['values']
                self.assertEqual(sum(x != y for x, y in zip(a, b)),
                                 {'pair': 2, 'quartet': 4, 'edit': 1}[exp])
                self.assertEqual(len(set(row['keys'])), len(a))

    def test_reversal(self):
        panel = worlds('edit', list('abcdefgh'))
        y = [row['values'] for row in panel]
        swapped = [pair[::-1] for pair in y]
        for pred, expected in [(y, (2, 0)), (swapped, (0, 2))]:
            s = count(panel, pred)
            self.assertEqual((s['full'], s['reverse_full']), expected)
            self.assertEqual(s['stable'], 6)
        self.assertEqual(count(panel, [['????', '????']] * 2)['invalid'], 16)
        with self.assertRaises((AssertionError, ValueError)):
            count(panel, y[:1])
