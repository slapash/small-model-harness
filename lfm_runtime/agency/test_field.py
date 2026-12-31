import unittest
from collections import Counter

from . import bench


class Field(unittest.TestCase):
    @unittest.skipUnless((bench.ROOT / "multiple").exists(), "private benchmark cache")
    def test_panel(self):
        from . import field

        rows = field.panel()
        self.assertEqual(
            Counter(x[0] for x in rows),
            {"simple": 100, "multiple": 100, "irrelevant": 100},
        )
        fresh = {field.key(x[2]) for x in rows}
        self.assertEqual(len(fresh), 300)
        self.assertFalse(fresh & {field.key(x[2]) for x in bench.examples()})
        self.assertEqual(len({x[1] for x in rows}), 300)
        for k, i, g, fs, target in rows:
            self.assertEqual(k == "multiple", len(fs) > 1)
            self.assertFalse(bench.meets(k, target, False))
            self.assertTrue(bench.meets(k, target, field.witness(target)))

    def test_no_cap_credit(self):
        from . import field

        for text, end, ok in [
            ("No available tool.", True, True),
            ("No available tool.", False, False),
            ("<tool_call>", True, False),
            ("", True, False),
        ]:
            raw = {"arm": "stock", "text": text, "trace": {"eos": end}, "call": None}
            self.assertEqual(
                field.grade(("irrelevant", 0, "x", [], None), raw)["ok"], ok
            )
        raw = {"arm": "agent", "text": "{}", "trace": {"eos": False}, "call": None}
        self.assertFalse(field.grade(("irrelevant", 0, "x", [], None), raw)["ok"])

    def test_rules_fixture(self):
        from . import field

        case = next(bench.dev())
        row = field.predict(None, "rules", case[2], case[3])
        self.assertTrue(field.grade(case, row)["ok"])
        self.assertEqual((row["prompt"], row["completion"]), (0, 0))
        self.assertGreater(row["seconds"], 0)

    def test_transfer_oracles(self):
        from . import field_transfer as t

        for tag, pos, neg in [
            ("startend:quotation", '"hi"', "x"),
            ("punctuation:no_comma", "hello", "a,b"),
            ("detectable_format:title", "<<Hi>>", "<< >>"),
            ("detectable_format:json_format", "```json\n{}\n```", "{"),
        ]:
            self.assertTrue(t.strict(tag, pos, True))
            self.assertFalse(t.strict(tag, neg, True))
            self.assertFalse(t.strict(tag, pos, False))
        self.assertFalse(t.strict("punctuation:no_comma", "", True))

    @unittest.skipUnless((bench.ROOT / "tau-db").exists(), "private transfer fixtures")
    def test_derived_episodes(self):
        from . import field
        from . import field_transfer as t

        rows = t.actions()
        self.assertEqual(Counter(r[0] for r in rows), {"apple": 7, "tau": 14})
        for kind, i, g, fs, truth in rows:
            got = field.witness(truth)
            self.assertTrue(t.success(kind, truth, got))
            self.assertFalse(t.success(kind, truth, False))
        self.assertEqual(Counter(r[0] for r in t.chats()), {"ifeval": 12, "multi": 3})
        self.assertEqual(
            len(t.effects(rows, {r[1]: field.witness(r[4]) for r in rows})), 5
        )
        self.assertFalse(t.effects(rows, {r[1]: None for r in rows}))

    @unittest.skipUnless((bench.ROOT / "tau-db").exists(), "private transfer fixtures")
    def test_bundle(self):
        from . import field_job as j

        work = j.requests()
        self.assertEqual(len(work), 351)
        self.assertEqual(len({x["id"] for x in work}), 351)
        self.assertTrue(
            all(
                set(x) == {"id", "g", "fs"} or set(x) == {"id", "chat", "limit"}
                for x in work
            )
        )
        self.assertEqual(sum(len(j.arms(x)) for x in work), 993)
        self.assertEqual(
            sum("fs" in x and x["id"].startswith("multiple_") for x in work), 100
        )

    def test_resume(self):
        from . import field_job as j

        work = [{"id": "a", "g": "read file", "fs": []}]
        row = {
            "id": "a",
            "source": "s",
            "request": j.F.digest(work[0]),
            "runs": [{"arm": k} for k in j.F.ARMS],
        }
        self.assertEqual(j.validate(work, [row], "s"), {"a"})
        for wrong in (
            [row, row],
            [dict(row, source="x")],
            [dict(row, request="x")],
            [dict(row, runs=[])],
            [dict(row, id="wrong")],
        ):
            with self.assertRaises(ValueError):
                j.validate(work, wrong, "s")
