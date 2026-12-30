import unittest
from prefix import EXPS, donor_ids, validate_route, allocate, validate


class PrefixTest(unittest.TestCase):
    def test_exact_inputs(self):
        for name, prefix in zip(EXPS, ([], [124894], [8187]*3), strict=True):
            self.assertEqual(donor_ids(name, [27000, 44000]), [prefix+[27000], prefix+[44000]])
        for bad in ([], [27000]*2, [8187], [124894]):
            with self.assertRaises(AssertionError):
                donor_ids('bos', bad)

    def test_detect_bad_exit(self):
        good = dict(count=64, blocks=3, length=2, linf=0, downstream=0, reference_calls=2)
        validate_route('bos', good, 64)
        for key, value in dict(count=32, blocks=4, length=1, linf=1e-9, downstream=1, reference_calls=1).items():
            with self.assertRaises(AssertionError):
                validate_route('bos', dict(good, **{key:value}), 64)

    def test_global_uniqueness(self):
        omitted = set(range(20000, 20100))
        panels = allocate(list(range(20000, 21800)), omitted)
        ids = [v for name in EXPS for s in ('dev','test') for v in validate(name, panels[name+'_'+s])]
        self.assertEqual(len(set(ids)), 1440)
        self.assertTrue(omitted.isdisjoint(ids))
