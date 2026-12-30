import unittest
from cube_audit import unfold, metrics, classify


class CubeAudit(unittest.TestCase):
    def test_unfold_and_three_axes(self):
        entry = dict(
            keys=['abcdefgh', 'efghabcd'],
            values=['KLMNOPQR', 'MNOPQRKL'],
            queries='ab',
        )
        q, y, tables = unfold([entry], 8, 0)
        self.assertEqual(''.join(q), 'abababab')
        self.assertEqual(len(set(y)), 8)
        obs = [[t, 4.0, 1.0] for t in y]
        obs[0][2] = 4.0  # tie on row 0
        s, ok = metrics(y, obs)
        self.assertEqual((s['full'], s['ties'], s['qboth'], s['kboth'], s['vboth']), (0, 1, 3, 3, 3))
        self.assertFalse(ok[0])
        self.assertEqual(classify(0, y, obs[0], tables[0]), 'tie')
        self.assertEqual(classify(0, y, [y[2], 4.0, 1.0], tables[0]), 'kswap')
        self.assertEqual(classify(0, y, [y[4], 4.0, 1.0], tables[0]), 'vswap')
