import unittest
from grade import decode, choose
from tables import worlds, count, verdict


class TestGrade(unittest.TestCase):
    def test_unrestricted(self):
        panel = worlds('pair', ['pear', 'lime'])
        obs = [[334, 1., 0.], [378, 3., 2.], [513, 7., 6.], [334, 3., 3.]]
        self.assertEqual(decode(panel, obs), [['AB', '??']])
        with self.assertRaises(AssertionError):
            decode(panel, obs[1:])

    def test_gates(self):
        panel = worlds('pair', list(range(32)))
        y = [x['values'] for x in panel]
        no = [['??', '??']]*16
        zero = count(panel, no)
        yes = count(panel, y)
        self.assertEqual(choose([yes, yes]), 0)
        self.assertEqual(choose([zero, yes]), 1)
        arms = dict(visible=yes, blank=zero, native=yes, writer=yes,
                    wrong=count(panel, [p[::-1] for p in y]))
        self.assertEqual(verdict(arms), 'pass')
        self.assertEqual(verdict(dict(arms, wrong=yes)), 'reversal_gate')
        self.assertEqual(verdict(dict(arms, native=zero)), 'native_gate')
        self.assertEqual(verdict(dict(arms, writer=zero)), 'writer_below_gate')
