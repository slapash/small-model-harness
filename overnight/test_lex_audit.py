import unittest
from lex_audit import recount, inventory, twins


class Audit(unittest.TestCase):
    def test_tie_other_outside(self):
        row = dict(keys=[11, 12], values=[[21, 22], [23, 24]])
        obs = [[21, 2, 2], [21, 2, 1], [13, 2, 1], [24, 2, 1]]
        stats, hits, sets = recount([row], obs)
        self.assertEqual((hits, sets), ([False, False, False, True], [False]))
        self.assertEqual([stats[k] for k in ('ties', 'other_slot', 'outside')], [1, 1, 1])
        twins(obs, obs[2:]+obs[:2], 2)
        with self.assertRaises(AssertionError):
            twins(obs, obs, 2)

    def test_collision_contract(self):
        keys = [1, 2, 3, 4]
        a = [5, 6, 7, 8]
        for b in ([5, 6, 7, 9], [5, 6, 5, 6], [5, 6, 9, 6]):
            with self.assertRaises(AssertionError):
                inventory([dict(keys=keys, values=[a, b])], True)
