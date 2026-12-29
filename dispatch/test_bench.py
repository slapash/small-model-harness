import unittest
from bench import CASES, first, evidence, follow, grade, summarize, execute, bound

class TestBench(unittest.TestCase):
    def test_balance(self):
        self.assertEqual(len(CASES),6)
        self.assertEqual(sorted([list(c['catalog']).index(c['target']) for c in CASES]),[0,0,1,1,2,2])
        for c in CASES:
            txt,opts=first(c)
            self.assertEqual(len(opts),3)
            self.assertTrue(all(x in txt for x in opts))
            self.assertEqual(first(dict(c,target='zzz')),first(c))
            self.assertNotEqual(*[evidence(c,c['target'],j) for j in (0,1)])
            self.assertEqual({bound(c,evidence(c,c['target'],j)) for j in (0,1)},{'hold()','release()'})
    def test_no_oracle_replacement(self):
        for c in CASES:
            def wrong(prompt,opts):
                return {'raw':next(x for x in opts if c['target'] not in x),'reason':'stop'}
            row=execute(c,wrong)
            self.assertFalse(grade(c,row)['route'])
            self.assertEqual(grade(c,row)['verified'],0)
            bad=execute(c,lambda p,o:dict(raw='x',reason='stop'))
            self.assertEqual(bad['next'],[])
            with self.assertRaises(ValueError):summarize([bad]*6)
    def test_fork(self):
        for c in CASES:
            def constant(prompt,opts):
                return dict(raw='release()' if len(opts)==2 else 'check('+c['target']+')',reason='stop')
            row=execute(c,constant);g=grade(c,row)
            self.assertEqual(g['verified'],1); self.assertFalse(g['both']);self.assertEqual(len(row['next']),2)
