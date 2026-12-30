import unittest
from portable import ARMS10, SITES, BOS, payload, route10, grades


class PortableTest(unittest.TestCase):
    def test_payload_no_table_context(self):
        seqs = [[20000+i, 30000+i] for i in range(4)]
        for k in ('joint','late'):
            self.assertEqual(payload(k,seqs,2), ([[BOS,*s] for s in seqs], [1,2]))
        self.assertEqual(payload('single',seqs,2), ([[BOS,v] for s in seqs for v in s], [1]))
        for k, s in [('native',seqs), ('joint',seqs[:3]), ('single',[[BOS,30000]]*4)]:
            with self.assertRaises(AssertionError):
                payload(k,s,2)

    def test_wrong_map_and_shape(self):
        trace = dict(cols=[10,11,15,16], length=21, donors=2, flip=[1,0], bos=BOS, width=2)
        route10(trace,1,2)
        for mistake in (dict(bos=0),dict(flip=[0,1]),dict(cols=[10,12,15,16]),dict(length=16)):
            with self.assertRaises(AssertionError):
                route10(trace | mistake,1,2)

    def test_no_rescue(self):
        scores = {k:dict(sets=32,changed=64,changed_both=64,full=32) for k in ARMS10}
        for k in SITES:
            scores[k+'_wrong'].update(full=0, changed_both=0,reverse_full=32)
        scores['blank'].update(full=0,changed_both=0)
        self.assertEqual(grades(scores)[0], 'pass')
        scores['joint']['full'] = scores['joint_wrong']['reverse_full'] = 29
        self.assertEqual(grades(scores)[0], 'native_gap')
        scores['native']['full'] = scores['native_wrong']['reverse_full'] = 28
        self.assertEqual(grades(scores)[0], 'native_gate')
        scores['visible']['full'] = 28
        self.assertEqual(grades(scores)[0], 'visible_gate')
