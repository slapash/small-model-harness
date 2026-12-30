import unittest
from cache_audit import audit_pair, check_twins


class TestCacheAudit(unittest.TestCase):
    def test_order_statistics(self):
        self.assertTrue(audit_pair([1,5,4], [2,5,5], 1))
        self.assertFalse(audit_pair([1,5,5], [2,5,5], 0))
        with self.assertRaises(AssertionError):
            audit_pair([1,5,4], [1,5,3], .5)
        with self.assertRaises(AssertionError):
            audit_pair([1,6,2], [2,6,2], 1)
        with self.assertRaises(AssertionError):
            audit_pair([1,5,4], [2,6,3], 1.5)

    def test_batch_swap(self):
        v = [[i,5,4] for i in range(16)]
        swap = [v[i ^ 4] for i in range(16)]
        check_twins(v, swap)
        with self.assertRaises(AssertionError):
            check_twins(v, v[::-1])
        with self.assertRaises(AssertionError):
            check_twins(v, [[4,5,3]] + swap[1:])
