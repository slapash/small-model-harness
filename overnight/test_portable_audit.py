import unittest
from portable_audit import compare, validate_trace


class AuditPortable(unittest.TestCase):
    def test_ties_are_not_equal_to_decisive(self):
        x = [[[5,4,3]], [[7,4,4]]]
        y = [[[5,4,2]], [[7,4,3]]]
        self.assertEqual(compare(x,y), dict(rows=2, decisions=1, scores=0))
        with self.assertRaises(AssertionError):
            compare(x,y[:1])

    def test_span_only(self):
        t = dict(bos=124894,width=2,cols=[2,3,8,9],length=13,donors=2,flip=[1,0])
        validate_trace(t,1,2)
        for bad in [dict(bos=1),dict(cols=[2,3,3,4]),dict(cols=[2,3,8,10]),
                    dict(width=1), dict(flip=[0,1]), dict(length=9)]:
            with self.assertRaises(AssertionError):
                validate_trace(dict(t,**bad),1,2)
