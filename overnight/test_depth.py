import unittest
from depth import halo, grades, SITES, ARMS9, trajectory


class DepthTest(unittest.TestCase):
    def test_radius(self):
        self.assertEqual(halo([1,2,6,7],14), list(range(1,14)))
        with self.assertRaises(AssertionError):
            halo([1,2,6,7],13)

    def test_tie(self):
        self.assertNotEqual(trajectory([[[1,5,5]]]), trajectory([[[1,5,4]]]))

    def test_boundary(self):
        s = {k:dict(sets=32,full=29,changed=64,changed_both=58,reverse_full=0) for k in ARMS9}
        s['blank'].update(full=0,changed_both=0)
        for name in SITES:
            s[name+'_wrong'].update(full=0,changed_both=0,reverse_full=29)
        s['b2']['full'] = s['b2_wrong']['reverse_full'] = 25
        self.assertEqual(grades(s,True)[0],'pass')
        self.assertEqual(grades(s,False)[0],'halo_mismatch')
        s['b2']['full'] = s['b2_wrong']['reverse_full'] = 26
        self.assertEqual(grades(s,True)[0],'small_gain')
        s['visible']['full'] = 28
        self.assertEqual(grades(s,True)[0],'visible_gate')
