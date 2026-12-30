import unittest
from prefix_audit import route, parity_check


class AuditExit(unittest.TestCase):
    def test_call_count_and_reference(self):
        valid = dict(count=256, blocks=3, length=2, linf=0, downstream=0, reference_calls=8)
        route(valid, 2, 256)
        for key in valid:
            with self.assertRaises(AssertionError):
                route(dict(valid, **{key: valid[key]+1}), 2, 256)

    def test_inert_hook_and_visible_perturbation(self):
        valid = dict(tap=0, identity=0, after=0, active=1.0)
        parity_check(valid)
        for key in valid:
            with self.assertRaises(AssertionError):
                parity_check(dict(valid, **{key: 1-valid[key]}))
