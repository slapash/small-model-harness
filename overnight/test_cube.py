import unittest
from cube import design, validate, gold, score, eligible, rows, grade


class TestCube(unittest.TestCase):
    def test_disjoint(self):
        bank = design()
        self.assertEqual(validate(bank)['distinct_functions'],480)
        for pair in bank.values():
            dev, test = [set(''.join(k+v+q for e in pair[s] for k,v,q in rows(e))) for s in ('dev','test')]
            self.assertFalse(dev & test)
        p = bank['eight']['test']
        p[1] = p[0]
        with self.assertRaises(AssertionError):
            validate(bank)

    def test_roles(self):
        p = design()['nine']['dev']
        y = gold(p)
        for i in range(0,len(y),8):
            self.assertEqual(len(set(y[i:i+8])),8)
        pred = lambda bit: score(p,[[y[i^bit],3,2] for i in range(len(y))])
        stats = {a:pred(0) for a in ('visible','native','joint')}
        stats['blank'] = score(p,[[1,3,2]]*len(y))
        for j,role in enumerate('qkv'):
            s = stats[role+'swap'] = pred(1<<j)
            self.assertEqual((s['correct'],s[role+'reverse']),(0,len(p)))
        self.assertEqual(grade(stats),'pass')
        stats['kswap']=pred(1)
        self.assertEqual(grade(stats),'kswap_gate')

    def test_no_restricted_choice(self):
        p = design()['ten']['test'][:1]
        t = [[i,2,1] for i in gold(p)]
        t[0][2]=2
        t[1][0]=127999
        s = score(p,t)
        self.assertEqual((s['correct'],s['ties'],s['kboth'],s['full']),(6,1,2,0))
        self.assertFalse(eligible(dict(sets=10,full=9,qboth=36,kboth=35,vboth=39)))
        self.assertTrue(eligible(dict(sets=10,full=9,qboth=36,kboth=36,vboth=39)))
