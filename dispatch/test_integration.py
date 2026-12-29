import unittest
from integration import adjudicate, evaluate, wiring

class ReaderGate(unittest.TestCase):
    def group(self,i):
        gold=['lookup(blue)','NONE','CLARIFY','reach(blue, red)','reach(red, blue)']
        return [dict(group_id=str(i),case_id=f'{i}-{j}',candidates=['blue','red','mint','green'],gold=y,pred=y,shuffled='NONE') for j,y in enumerate(gold)]
    def test_integrity(self):
        rows=self.group(1)+self.group(2)
        self.assertEqual(evaluate(rows,'pred',2)['all_five'],2)
        for malformed in [[],rows[:-1],rows[:-1]+rows[:1],rows+rows]:
            with self.assertRaises(ValueError):evaluate(malformed,'pred',2)
    def test_wiring(self):
        rows=self.group(1);rows[0]['pred']='lookup(green)'; rows[1]['pred']='lookup(blue)'
        result=wiring(rows)
        self.assertEqual(result['correct_lookups_both'],0)
        self.assertEqual(result['simulated_calls'],4)
        self.assertEqual(result['spurious_lookups'],1)
        self.assertEqual(len(result['traces']),3)
    def test_fail_closed(self):
        replay=sum((self.group(i) for i in range(4)),[])
        new=sum((self.group(i) for i in range(16)),[])
        self.assertTrue(adjudicate(replay,new,'shuffled')['pass'])
        new[1]['pred']='lookup(blue)'
        self.assertFalse(adjudicate(replay,new,'shuffled')['pass'])
        new[1]['pred']='NONE'
        self.assertFalse(adjudicate(replay,new,'pred')['pass'])
        for r in replay:r['pred']='INVALID'
        self.assertFalse(adjudicate(replay,new,'shuffled')['pass'])
