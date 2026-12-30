import unittest
from depth_audit import compare, validate_trace


class AuditDepth(unittest.TestCase):
    def test_ties_are_not_equal_to_decisive(self):
        x = [[[5,4,3]], [[7,4,4]]]
        y = [[[5,4,2]], [[7,4,3]]]
        self.assertEqual(compare(x,y), dict(rows=2, decisions=1, scores=0))
        with self.assertRaises(AssertionError):
            compare(x,y[:1])

    def test_post_value_positions(self):
        trace = dict(kernel=7, cols=[1,2,6,7], expanded=list(range(1,14)), length=15, donors=2, flip=[1,0])
        validate_trace(trace,1,2)
        trace['expanded'].remove(3)
        with self.assertRaises(AssertionError):
            validate_trace(trace,1,2)
