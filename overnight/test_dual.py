import unittest
from dual import design, rows, gold, score, validate, eligible, choose


class DualTest(unittest.TestCase):
    def test_separate_maps_and_two_independent_controls(self):
        bank = design()
        self.assertEqual(validate(bank)['distinct_functions'], 240)
        for panels in bank.values():
            for p in panels.values():
                targets = gold(p)
                for i in range(0,len(targets),4):
                    self.assertEqual(len(set(targets[i:i+4])),4)
                for e in p:
                    r = rows(e)
                    for i,(k,v,q) in enumerate(r):
                        self.assertEqual(r[i^1][:2],(k,v))
                        self.assertNotEqual(q, r[i^1][2])
                        self.assertEqual(r[i^2][2],q)
                        self.assertTrue(all(x!=y for x,y in zip(v,r[i^2][1])))
            saved = panels['test'][0]
            panels['test'][0] = panels['dev'][0]
            with self.assertRaises(AssertionError):
                validate(bank)
            panels['test'][0] = saved

    def test_ties_cannot_pass_and_swaps_are_not_interchangeable(self):
        p = design()['five']['dev']
        y = gold(p)
        s = score(p,[[v,2,1] for v in y])
        self.assertTrue(eligible(s))
        self.assertEqual(s['qboth'],32)
        self.assertEqual(s['vboth'],32)
        self.assertEqual(choose([s,s]),0)
        self.assertFalse(eligible(score(p,[[v,2,2] for v in y])))
        for j,name in [(1,'q'),(2,'v')]:
            rev = score(p,[[y[i^j],2,1] for i in range(len(y))])
            self.assertEqual(rev['correct'],0)
            self.assertEqual(rev[name+'reverse'],8)
            self.assertEqual(rev[('v' if j==1 else 'q')+'reverse'],0)
