import json,unittest
from apply_policy import apply

class ApplyTests(unittest.TestCase):
    def setUp(self):
        self.base=dict(proposal=dict(raw='check(lake)',reason='stop'),catalog=['lake','oak'],stock={'lake':9,'oak':40},quantity=7,reserve=2)
    def test_replay(self):
        self.assertEqual(apply(json.dumps(self.base))['decision'],'release()')
        self.base['stock']['lake']=8
        self.assertEqual(apply(json.dumps(self.base))['decision'],'hold()')
    def test_untrusted(self):
        for raw in [42,[],{},None,'check(oak) or check(lake)','check(unknown)']:
            self.base['proposal']['raw']=raw
            self.assertEqual(apply(json.dumps(self.base))['status'],'abstain')
    def test_malformed_or_leaky(self):
        for changes in [dict(catalog='lake'),dict(catalog=['lake','lake']),dict(quantity=True),dict(target='lake'),dict(stock={}),dict(proposal=dict(raw='check(lake)',reason='length'))]:
            self.assertEqual(apply(json.dumps(self.base|changes))['status'],'abstain')
        for bad in ['foo','{}','null',json.dumps(self.base).replace('"lake": 9','"lake": 0, "lake": 9')]:
            self.assertEqual(apply(bad)['status'],'abstain')
