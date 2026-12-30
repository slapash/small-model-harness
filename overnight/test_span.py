import unittest
from copy import deepcopy
from span import allocate8, validate8, results, grades, WIDTHS, ARMS8


class SpanTest(unittest.TestCase):
    def setUp(self):
        self.panels = allocate8(list(range(2000,5000))+list(range(21000,26000)), {2000,21000})
        self.p = self.panels['two_dev']
        self.obs = [[[v,4,3] for v in seq] for r in self.p for seq in r['answers']]

    def test_no_reuse(self):
        ids = [v for n in WIDTHS for sp in ('dev','test') for v in validate8(n,self.panels[n+'_'+sp])]
        self.assertEqual(len(set(ids)),1764)
        self.assertTrue(set(ids).isdisjoint({2000,21000}))
        self.p[1]['answers'][0][1] = self.p[0]['answers'][1][0]
        with self.assertRaises(AssertionError):
            validate8('two', self.p)

    def test_exact_and_swaps(self):
        y = results(self.p,self.obs)
        self.assertEqual((y['full'],y['changed_both'],y['correct']), (10,20,40))
        swap = [self.obs[i^2] for i in range(40)]
        z = results(self.p,swap)
        self.assertEqual((z['full'],z['reverse_full'],z['correct']), (0,10,0))
        self.obs[4][1][2] = 4
        self.obs[0][0][0] = 2
        bad = results(self.p,self.obs)
        self.assertEqual((bad['full'],bad['changed_both'],bad['correct'],bad['ties']), (8,18,38,1))
        self.assertEqual(bad['prefix'], [39,38])
        with self.assertRaises(AssertionError):
            results(self.p,self.obs[:-1])

    def test_no_rescue(self):
        y = results(self.p,self.obs)
        w = results(self.p,[self.obs[i^2] for i in range(40)])
        b = results(self.p,[[[1,1,0]]*2]*40)
        s = {k:(b if k=='blank' else w if 'wrong' in k else y) for k in ARMS8}
        self.assertEqual(grades(s), ('pass','pass','pass'))
        s['short'] = dict(y,full=8)
        self.assertEqual(grades(s), ('span_below_gate','span_below_gate','pass'))
        s['visible'] = dict(y,full=8)
        self.assertEqual(grades(s), ('visible_gate',)*3)
