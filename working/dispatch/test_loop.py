import unittest
from loop import resolve,stock_policy,dispatch,registry

class TestLoop(unittest.TestCase):
    def test_invalid_never_executes(self):
        def fail(*a):self.fail('invalid proposal was executed')
        for raw,why in [('check(b)','stop'),('check(a)','length'),('check(a) extra','stop')]:
            got=resolve(dict(raw=raw,reason=why),{'check(a)':'a'},fail,fail)
            self.assertEqual(got['status'],'abstain')
    def test_wrong_but_permitted(self):
        got=dispatch(dict(raw='check(b)',reason='stop'),['a','b'],dict(a=40,b=0),2,1)
        self.assertEqual(got['decision'],'hold()');self.assertEqual(got['key'],'b')
        self.assertEqual(dispatch(dict(raw='check(a)',reason='stop'),['a','b'],dict(b=40),2,1)['status'],'abstain')
    def test_exact(self):
        self.assertEqual(stock_policy(9,8,1),'release()');self.assertEqual(stock_policy(8,8,1),'hold()')
        for n in [True,-1,1.0,None]:
            with self.assertRaises(ValueError):stock_policy(n,1,1)
    def test_reader(self):
        bad=lambda *args: self.fail('should not be called')
        for x in ['NONE','CLARIFY']:
            self.assertEqual(registry(x,['a','b'],bad,bad)['decision'],x)
        self.assertEqual(registry('lookup(c)',['a','b'],bad,bad)['status'],'abstain')
        self.assertEqual(registry('lookup(a)',['a','b'],lambda name:'ok',lambda k,e:'pass' if e=='ok' else 'fail')['decision'],'pass')
