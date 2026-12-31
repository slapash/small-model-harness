import unittest

from .transfer import conditions, decide, fresh, grade, parsed


class TestTransfer(unittest.TestCase):
    def test_dependency(self):
        for i, (text, need) in enumerate(conditions()):
            self.assertTrue(text)
            outcomes = [decide(need, sign) for sign in (True, False)]
            self.assertEqual(sum(outcomes), 1)
            self.assertEqual(outcomes[0], need)
        self.assertEqual(i + 1, 8)

    def test_hold_and_resume(self):
        self.assertTrue(grade(None, ("ls", {}), "ls")["joint"])
        for bad in [False, ("ls", {})]:
            self.assertFalse(grade(bad, ("ls", {}), "ls")["joint"])
        self.assertFalse(grade(None, None, "ls")["joint"])
        self.assertFalse(grade(None, ("du", {}), "ls")["joint"])

    def test_receipt(self):
        self.assertTrue(parsed("Distinct rows: 33.", 33))
        self.assertTrue(parsed("33", 33))
        self.assertFalse(parsed("3 or 33", 33))
        self.assertFalse(parsed("33 rows failed", 33))
        self.assertFalse(parsed("Distinct rows: 133.", 33))

    def test_split(self):
        def example(k, d):
            return {
                "date": d,
                "project": k,
                "session": k,
                "case": {
                    "kind": "page",
                    "start": 1,
                    "end": k,
                    "total": k,
                    "rows": list(range(k)),
                    "family": "docs",
                },
            }

        a = example(1, 10)
        b = example(2, 11)
        c = example(3, 12)
        late = example(4, 13)
        self.assertEqual(
            fresh(
                [a],
                [
                    a,
                    dict(late, session=1),
                    example(5, 10),
                    b,
                    c,
                    dict(b, project=9, session=9),
                ],
            ),
            [c, b],
        )
