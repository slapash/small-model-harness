import unittest
from quad_audit import positions, stock, route


class TestAudit(unittest.TestCase):
    def test_edit_new_values_and_reuse(self):
        panel = [dict(keys=[1,2,3,4], values=[[5,6,7,8],[9,6,7,8]])]
        self.assertEqual(stock('edit', panel), list(range(1,10)))
        panel[0]['values'][1][0] = 6
        with self.assertRaises(AssertionError):
            stock('edit', panel)

    def test_duplicate_is_not_two_edits(self):
        row = dict(keys=[1,2,3,4], values=[[5,6,7,8],[6,6,7,8]])
        hits = [1,1,1,1,1,0,1,1]
        p = positions([row], hits)
        self.assertEqual(p['source_miss'], [0,1,0,0])
        self.assertEqual(p['changed'], [1,0,0,0])
        self.assertEqual(p['stable_miss'], [0,1,0,0])
        self.assertEqual(p['destination_miss'], [0,0,0,0])
        self.assertEqual(p['directions'][1][0], 1)
        row['values'].reverse()
        self.assertEqual(positions([row],hits[4:]+hits[:4]),p)

    def test_partial_batch(self):
        r = dict(blocks=3, length=2, count=80, linf=0, downstream=0, reference_calls=3)
        route(r,2,80)
        with self.assertRaises(AssertionError):
            route(dict(r,reference_calls=2),2,80)
