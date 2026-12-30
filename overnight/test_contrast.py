import unittest
from copy import deepcopy
from contrast import (design,validate,rows,gold,score,check_arms,ARMS,diagnose)


class ContrastTest(unittest.TestCase):
    def setUp(self):
        self.bank = design()
        self.p = self.bank['value']['test']
        self.y = gold(self.p)
        self.x = [[v,9.,8.] for v in self.y]
        self.arms = {}
        for k in ARMS:
            obs = [[12,3.,1.] for _ in self.x] if k=='blank' else deepcopy(self.x)
            if k.endswith('wrong'):
                obs = [obs[i^1] for i in range(len(obs))]
            self.arms[k] = dict(obs=obs, stats=score(self.p,obs),
                candidates=[[a if t==v else 0. for v in [334,378,340,1549,766,895,403]] for t,a,b in obs])

    def test_disjoint(self):
        self.assertEqual(validate(self.bank)['tables'],480)
        self.bank['value']['dev'][0] = self.p[0]
        with self.assertRaises(AssertionError):
            validate(self.bank)

    def test_roles(self):
        self.assertEqual(self.y[:8],[334,766,378,766,766,334,766,378])
        for k in ('key','position'):
            self.assertEqual(gold(self.bank[k]['dev'])[:8],[334,766,334,766,766,334,766,334])
        a,_,b,*_ = rows(self.bank['position']['dev'][0])
        self.assertEqual(dict(zip(*a[:2])),dict(zip(*b[:2])))
        self.assertEqual((a[0][4],b[0][0]),('V','V'))

    def test_swapped_gate_and_abstain(self):
        self.assertEqual(check_arms(self.p,self.arms),'pass')
        self.x[0][1] = 8.
        s = score(self.p,self.x)
        self.assertEqual((s['ties'],s['full'],s['both'],s['correct']),(1,31,127,255))
        self.arms['wrong']['obs'][0][1] += 1
        with self.assertRaises(AssertionError):
            check_arms(self.p,self.arms)

    def test_known_rescues_and_confound(self):
        for i in range(8):
            self.arms['writer']['obs'][8*i] = [766,4.,1.]
        d = diagnose(self.p,self.arms)
        self.assertTrue(d['replicated'] and d['rescue'])
        self.assertEqual((d['fixed'],d['broken'],d['p']), (8,0,1/256))
        self.arms['native']['obs'][0][0] = 766
        self.assertFalse(diagnose(self.p,self.arms)['replicated'])
