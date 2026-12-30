import unittest
from gain import allocate, validate, select, improved, EXPS, GRID, adjust


class GainTests(unittest.TestCase):
    def test_unique_and_disjoint(self):
        panels = allocate(list(range(19000, 30000)), {20035, 19010})
        used = []
        for name in EXPS:
            for split, n in [('dev', 16), ('test', 64)]:
                rows = panels[name+'_'+split]
                self.assertEqual(len(rows), n)
                used.extend(validate(name, rows))
        self.assertEqual(len(set(used)), 1440)
        self.assertTrue(set(used).isdisjoint({20035, 19010}))
        with self.assertRaises(AssertionError):
            allocate(list(range(20000, 20480)), set())

    def test_dev_order(self):
        s = dict(full=12, changed_both=25, correct=57, sets=16)
        grid = [s.copy() for g in GRID]
        self.assertEqual(select(grid), 1)
        grid[-1]['correct'] += 1
        self.assertEqual(select(grid), GRID[-1])
        grid[-2]['changed_both'] += 1
        self.assertEqual(select(grid), GRID[-2])
        grid[1]['full'] += 1
        self.assertEqual(select(grid), GRID[1])
        with self.assertRaises(AssertionError):
            select(grid[:2])

    def test_predeclared_threshold(self):
        base = dict(full=51, correct=230, sets=64)
        self.assertTrue(improved(base, dict(base, full=55)))
        self.assertFalse(improved(base, dict(base, full=55, correct=229)))
        self.assertFalse(improved(base, dict(base, full=54, correct=245)))

    def test_three_directions(self):
        for method, expected in zip(EXPS, [12, 10, 9], strict=True):
            self.assertEqual(adjust(method, 2, 6, 2, 3), expected)
            self.assertEqual(adjust(method, 1, 6, 2, 3), 6)
        with self.assertRaises(AssertionError):
            adjust('whole', -1, 6, 2, 3)
