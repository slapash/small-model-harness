import unittest
from relay import design, gold, score, validate, grade, HOPS


class Relay(unittest.TestCase):
    def test_unique_functions_and_counterfactuals(self):
        bank = design()
        funcs = [tuple(f) for panels in bank.values() for block in panels.values()
                 for entry in block for f in entry['maps']]
        self.assertEqual(len(set(funcs)), 480)
        for name,hops in HOPS.items():
            for part in bank[name].values():
                paths = gold(part)
                self.assertEqual(len(paths), len(part)*6)
                for i,r in enumerate(paths):
                    self.assertEqual(len(r), hops)
                    self.assertTrue(all(x != y for x,y in zip(r,paths[i^1])))

    def test_recovery_is_not_success(self):
        p = design()['three']['dev'][:1]
        y = gold(p)
        rows = [[[v,2,1] for v in path] for path in y]
        self.assertEqual(score(p,rows)['full'],1)
        rev = [[r[0]]+rows[i^1][1:] for i,r in enumerate(rows)]
        self.assertEqual(score(p,rev)['reverse_full'],1)
        self.assertEqual(score(p,rev)['both'],0)
        rows[0][1][2] = 2
        s = score(p,rows)
        self.assertEqual((s['full'],s['correct'],s['final'],s['both']), (0,5,6,2))
        self.assertEqual(s['prefix'],[6,5,5])
        with self.assertRaises(AssertionError):
            score(p, rows[:-1])

    def test_gate_order(self):
        full = dict(sets=30,full=27,both=81,reverse_full=0)
        arms = dict(visible=full,native=full,soft=dict(full,full=24),hard=full,
                    wrong=dict(full,both=0,full=0,reverse_full=24,reverse_both=81),blank=dict(full,both=0,full=0))
        self.assertEqual(grade(arms),'pass')
        arms['wrong']['both'] = 1
        self.assertEqual(grade(arms),'reversal_gate')
        arms['soft']['both'] = 80
        self.assertEqual(grade(arms),'soft_gate')
        arms['visible'] = dict(full, full=26)
        self.assertEqual(grade(arms),'visible_gate')
