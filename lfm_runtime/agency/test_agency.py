import unittest

from .intent import cases, contract, permission


class IntentTest(unittest.TestCase):
    def test_reference(self):
        seen = set()
        for split in ("train", "dev", "test"):
            rows = cases(split)
            self.assertGreaterEqual(len(rows), 16)
            for a, b in zip(rows[::2], rows[1::2], strict=True):
                self.assertNotEqual(a["allow"], b["allow"])
                self.assertEqual(a["target"], b["target"])
                for r in (a, b):
                    self.assertNotIn(r["request"], seen)
                    seen.add(r["request"])

    def test_correction(self):
        self.assertFalse(
            permission("Patch cat.py. Actually, just explain it.", "cat.py")
        )
        self.assertFalse(
            permission("We could fix cat.py if necessary but I'd rather not.", "cat.py")
        )
        self.assertFalse(permission("Fix only dog.py, not cat.py.", "cat.py"))
        self.assertTrue(permission("Fix only dog.py, not cat.py.", "dog.py"))

    def test_evidence(self):
        c = contract(
            [
                "Repair oak.py if tests fail. Then verify it.",
                "Do not modify anything yet.",
            ]
        )
        self.assertTrue(c["restricted"])
        self.assertTrue(c["verify"])
        self.assertIn("oak.py", c["entities"])
        self.assertTrue(c["conditions"])
