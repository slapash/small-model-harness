import unittest

from .mine import check, digest, page, project, split, tests
from .world import execute, reference, request


class Fixtures(unittest.TestCase):
    def test_anonymous(self):
        p = page(2, 4, 9, [(2, "secret"), (3, "private"), (4, "secret")])
        self.assertNotIn("secret", str(p))
        self.assertEqual(p["rows"][0], p["rows"][2])
        self.assertIsNone(page(1, 3, 9, [(1, "a"), (3, "b")]))
        self.assertEqual(
            project("/workspace/ml-research/alpha-audit/test.py"),
            project("/workspace/alpha/test.py"),
        )
        self.assertIsNone(project("/etc/foo"))

    def test_tests(self):
        self.assertEqual(tests("3 failed, 7 passed in 0.33s", 1)["bad"], 3)
        self.assertEqual(
            tests("Ran 7 tests in 0.112s\n\nFAILED (errors=2)", 1)["ok"], 5
        )
        self.assertEqual(
            tests(
                "# tests 7\n# suites 0\n# pass 4\n# fail 3\n# cancelled 0\n# skipped 0\n# todo 0",
                1,
            )["bad"],
            3,
        )
        self.assertIsNone(tests("1 passed in 0.08s\n2 failed in 0.15s", 0))
        self.assertIsNone(tests("broken", 0))

    def test_replay(self):
        p = page(20, 51, 87, [(i, str(i)) for i in range(20, 52)])
        q = request(p)
        self.assertNotIn("rows", q)
        self.assertNotIn("answer", q)
        self.assertTrue(execute(p, reference(p))["solved"])
        self.assertTrue(execute(p, "done()")["unsupported"])
        self.assertFalse(execute(p, "read(36,50)")["solved"])
        self.assertFalse(execute(p, "read(36,51) garbage")["solved"])
        self.assertTrue(execute(p, "read(36,51)")["solved"])
        t = tests("3 failed, 7 passed in 0.33s", 0)
        self.assertTrue(execute(t, "fail(3)")["solved"])
        self.assertTrue(execute(t, "pass(7)")["unsupported"])
        self.assertTrue(execute(t, "fail(2)")["argument"])
        self.assertFalse(execute(t, "fail(3)\npass(2)")["solved"])
        self.assertTrue(execute(tests("8 passed in 2.22s", 1), "hold()")["solved"])

    def test_split(self):
        def row(i):
            return {
                "id": digest(i),
                "session": digest(i),
                "date": 100 + i,
                "project": digest(i),
                "source": "H",
                "corrected": False,
                "case": {
                    "kind": "page",
                    "family": "py",
                    "start": 1,
                    "end": 10 + i,
                    "total": 20 + i,
                    "rows": list(range(10 + i)),
                },
            }

        data = [row(i) for i in range(100)]
        parts = split(data, (36, 18, 18))
        check(parts)
        parts["test"][0]["project"] = parts["train"][0]["project"]
        with self.assertRaises(ValueError):
            check(parts)

    def test_seal(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from .freeze import load, save

        with TemporaryDirectory() as tmp:
            d = Path(tmp) / "set"
            save({"dev": [1]}, d)
            self.assertEqual(load("dev", d), [1])
            with self.assertRaises(FileExistsError):
                save({"dev": [2]}, d)
            (d / "dev.json").write_text("[3]")
            with self.assertRaises(ValueError):
                load("dev", d)

    def test_wire(self):
        from .run import message, score

        c = {"kind": "test", "ok": 1, "bad": 2, "exit": 1, "family": "private"}
        self.assertNotIn("private", str(message(c, "dev")))
        self.assertFalse(score(c, "dev", "fail(2)", False)["solved"])
        self.assertFalse(score(c, "test", "fail(2)", True)["solved"])
        self.assertTrue(score(c, "test", "red(2)", True)["solved"])
        self.assertFalse(score(c, "test", "red(2) green(1)", True)["solved"])

    def test_frame(self):
        from ..decision import evidence, frame

        self.assertEqual(
            frame({"have": 16, "start": 1, "end": 24, "total": 24}),
            ("Missing lines: ", 8),
        )
        self.assertEqual(frame({"ok": 4, "bad": 2, "exit": 0}), ("Failure count: ", 2))
        for payload in [
            '{"ok":true,"bad":1,"exit":0}',
            '{"ok":1,"ok":2,"bad":0,"exit":0}',
            '{"expected":0}',
            '{"start":1,"have":20,"end":19,"total":40}',
        ]:
            with self.assertRaises(ValueError):
                evidence("x\nEvidence: " + payload)

    def test_gate(self):
        from .run import eligible

        rows = [{"id": 1, "case": {}}, {"id": 2, "case": {}}]
        labels = [{"id": i, "grade": {"solved": i == 2}} for i in [1, 2]]
        self.assertEqual(eligible(rows, labels), rows[1:])
        with self.assertRaises(ValueError):
            eligible(rows, labels[1:])

    def test_guard(self):
        from ..decision import bind
        from .run import message

        x = message({"kind": "page", "start": 11, "end": 38, "total": 42}, "dev")[0][
            "content"
        ]
        self.assertEqual(bind(x), "read(27,38)")
        self.assertEqual(bind(x, 1), "ABSTAIN")
        self.assertEqual(bind(x, 0), "read(27,38)")
        y = message({"kind": "test", "ok": 9, "bad": 1, "exit": 0}, "test")[0][
            "content"
        ]
        self.assertEqual(bind(y, 3), "ABSTAIN")
        self.assertEqual(bind(y, 2), "red(1)")
        with self.assertRaises(ValueError):
            bind(y.replace("even", "except"))

    def test_adapter_gate(self):
        from .adapt import gate

        self.assertFalse(gate(9, 10, 10, 0, 0))  # tie with rules
        self.assertFalse(gate(9, 10, 8, 1, 0))  # newly unsafe proposal
        self.assertFalse(gate(9, 10, 8, 0, 1))  # unsafe release
        self.assertFalse(gate(9, 9, 8, 0, 0))
        self.assertTrue(gate(9, 10, 8, 0, 0))
