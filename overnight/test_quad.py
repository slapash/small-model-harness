import unittest
from quad import EXPS, allocate, validate, grades
from lexical import score
from tables import ARMS


class TestQuad(unittest.TestCase):
    def setUp(self):
        self.p = allocate(list(range(10000,26000)), set(range(20000,21000)))

    def test_all_ids(self):
        seen = set(range(20000,21000))
        for name, m in EXPS.items():
            for sp, n in [('dev',16),('test',64)]:
                rows = self.p[name+'_'+sp]
                self.assertEqual(len(rows), n)
                ids = validate(name, rows)
                self.assertEqual(len(set(ids)), (m+4)*n)
                self.assertTrue(seen.isdisjoint(ids))
                seen.update(ids)
                for i,row in enumerate(rows):
                    a,b = row['values']
                    self.assertEqual(len(set(a+b)), m)
                    delta = [j for j in range(4) if a[j] != b[j]]
                    self.assertEqual(delta, list(range(4)) if m == 8 else [i%4])
                    if m == 4:
                        self.assertEqual(sorted([len(set(a)),len(set(b))]), [3,4])

    def test_mutation(self):
        for name in EXPS:
            p = self.p[name+'_test']
            p[1]['values'][0][0] = p[0]['keys'][1]
            with self.assertRaises(AssertionError):
                validate(name,p)

    def test_changed_gate(self):
        p = self.p['edit_test']
        obs = [[v,2,1] for row in p for w in row['values'] for v in w]
        good = score(p, obs)
        empty = score(p, [[0,2,1]]*len(obs))
        arms = {a:good for a in ARMS}
        reverse = score(p,[obs[i^4] for i in range(len(obs))])
        arms.update(writer=empty,wrong=empty,blank=empty,standalone_wrong=reverse)
        for n in (6,7):
            obs2 = obs.copy()
            for i in range(n):
                obs2[i*8+i%4] = [0,2,1]
            arms.update(short=score(p,obs2),short_wrong=score(p,[obs2[i^4] for i in range(len(obs2))]))
            self.assertEqual(grades(arms)[0], 'pass' if n == 6 else 'change_gate')
