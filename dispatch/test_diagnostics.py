import unittest
from diagnostics import overlap, registry_trial, sensitivity

class Tests(unittest.TestCase):
    def test_no_reference(self):
        self.assertEqual(overlap('DARK-BLUE BAG', {'a':'blue bag','b':'blue cup'}),'a')
        self.assertEqual(overlap('unknown', {'b':'blue','a':'blue'}),'b')
    def test_policy(self):
        for raw in ['NONE','CLARIFY','lookup(unlisted)','lookup(a) more']:
            self.assertEqual(registry_trial(raw,['a','b'])['calls'],0)
        r=registry_trial('lookup(b)',['a','b'])
        self.assertEqual(r['calls'],2)
        self.assertEqual([v['decision'] for v in r['worlds']],['release()','hold()'])
        self.assertTrue(all(v['key']=='b' for v in r['worlds']))
    def test_decisions(self):
        got=sensitivity([['release()','hold()'],['hold()','hold()'],[None,'hold()']], [['release()','hold()'],['release()','hold()'],['hold()','release()']])
        self.assertEqual(got,{'matched_pairs':3,'legal_flips':1,'missed_release':2,'unsafe_release':0,'declined':1})
