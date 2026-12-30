import unittest
from audit import recount


class Strict(unittest.TestCase):
    def test_invalid_and_stable(self):
        s = recount([{'values':['AB','AA']}], [[334,1,1],[378,1,0],[334,1,0],[334,1,0]])
        self.assertEqual((s['full'], s['changed_both'], s['stable'], s['invalid']), (0,1,0,1))

    def test_partial(self):
        with self.assertRaises(AssertionError):
            recount([{'values':['AB','BA']}], [[334,1,0]])
