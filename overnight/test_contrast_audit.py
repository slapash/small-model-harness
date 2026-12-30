import unittest
from contrast_audit import classify, answers


class Audit(unittest.TestCase):
    def test_foil_and_abstention(self):
        x = [4,0,1,0,5,0,0]
        self.assertEqual(classify([766,5,4],x,334,766),('foil',-1))
        self.assertEqual(classify([766,5,5],[5]+x[1:],334,766),('tie',0))
        with self.assertRaises(AssertionError):
            classify([334,5,4],x,334,766)
        with self.assertRaises(AssertionError):
            classify([7,6,4],x,334,766)

    def test_target_edits(self):
        self.assertEqual(answers('position'),answers('key'))
        self.assertEqual(answers('value'),[334,766,378,766,766,334,766,378])
