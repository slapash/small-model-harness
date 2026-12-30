import unittest
from span_audit import recount, accepted


class SpanAudit(unittest.TestCase):
    def test_continuation_and_ties(self):
        panel = [dict(keys=[7,8], answers=[[i,i+1] for i in (20,30,40,50)])]
        obs = [[[v,3,2] for v in seq] for seq in panel[0]['answers']]
        obs[0][1][2] = 3
        obs[1][0][0] = 21
        s, detail, sets = recount(panel,obs)
        self.assertEqual((s['prefix'],s['changed_both'],s['ties'],sets),([3,2],0,1,[False]))
        self.assertEqual(detail['first_error'],{'tie':1,'other_key':1})
        with self.assertRaises(AssertionError):
            recount(panel,obs[:3])

    def test_set_gate(self):
        z = dict(full=28, sets=32, changed_both=64, changed=64)
        self.assertFalse(accepted(z,90))
        self.assertTrue(accepted(z,85))
        self.assertFalse(accepted(dict(z,changed_both=57),85))
