import json
import unittest

from .audit import prompt
from .ledger import Facts, cap_span, measure, swap
from .replay import parse


class LedgerTests(unittest.TestCase):
    def test_r4_same_inputs_as_previous_failures(self):
        from .study import DATA, VISIBLE, path

        for key in ("post", "tail"):
            old = json.loads((DATA.parent / f"{key}-visible.json").read_text())
            new = json.loads(path("r4-" + key, VISIBLE).read_text())
            for a, b in zip(old["calls"], new["calls"], strict=True):
                for field in ("request", "raw_ids"):
                    self.assertEqual(a[field], b[field])

    def test_holdout_split_and_cross(self):
        from .study import specs, truth

        cases = specs()
        held = [v for n, v in cases.items() if n.startswith("r6-")]
        dev = [v["files"] for n, v in cases.items() if not n.startswith("r6-")]
        self.assertEqual(len(held), 6)
        self.assertEqual(len({v["directory"] for v in held}), 5)
        for v in held:
            for before in dev:
                after = v["files"]
                self.assertTrue(set(before).isdisjoint(after))
                self.assertTrue(set(before.values()).isdisjoint(after.values()))
                self.assertNotEqual(sum(before.values()), sum(after.values()))
        lower, upper = (cases[f"r6-tools-{x}"] for x in (136928, 136930))
        self.assertEqual(lower["files"], upper["files"])
        self.assertEqual(lower["cap"] + 1, truth(lower)["bytes"])
        self.assertEqual(upper["cap"] - 1, truth(upper)["bytes"])
        self.assertEqual(
            [truth(c)["action"] for c in (lower, upper)], ["SPLIT", "SHIP"]
        )

    def test_replay_rejects_wrong_vector_or_request(self):
        from .ledger_replay import match
        from .study import VISIBLE, path, specs

        key = "r5-under"
        case = specs()[key]
        records = {
            a: json.loads(path(key, a).read_text())
            for a in (VISIBLE, "ledger", "ledger-wrong")
        }
        match(records, case)
        wrong = records["ledger-wrong"]["calls"][1]
        for field, bad in [
            ("swapped", wrong["positions"][0]),
            ("request", "0" * 64),
            ("recipient", wrong["raw_ids"]),
            ("alternate_ids", wrong["fact_ids"]),
        ]:
            true = wrong[field]
            wrong[field] = bad
            with self.assertRaises(AssertionError):
                match(records, case)
            wrong[field] = true

    def test_repeat_is_a_failure_not_an_answer(self):
        from .replay import check
        from .study import assess, path, specs

        name, arm = "r5-under", "ledger-blank"
        case = specs()[name]
        record = json.loads(path(name, arm).read_text())
        with self.assertRaises(AssertionError):
            check(record, arm, case["files"], case["cap"])
        self.assertIsNone(assess(record, arm, case))
        for k, v in [("api_calls", 2), ("error", "unrelated"), ("completed", True)]:
            with self.assertRaises(AssertionError):
                assess({**record, k: v}, arm, case)
        record["calls"][1]["raw"] = '{"files":7,"bytes":37901076,"action":"SHIP"}'
        with self.assertRaises(AssertionError):
            assess(record, arm, case)

    def test_failed_literal_is_not_cleaned_up(self):
        from .replay import check
        from .study import VISIBLE, assess, path, specs

        name = "r5-strict"
        case = specs()[name]
        record = json.loads(path(name, VISIBLE).read_text())
        with self.assertRaises(AssertionError):
            check(record, VISIBLE, case["files"], case["cap"], True)
        self.assertIsNone(assess(record, VISIBLE, case))
        record["final"] = record["calls"][1]["raw"].split("</think>")[-1].strip()
        with self.assertRaises(AssertionError):
            assess(record, VISIBLE, case)

    def test_grading(self):
        from .ledger_replay import classify, reversal

        target = {"files": 3, "bytes": 12003, "action": "SHIP"}
        alt = {**target, "action": "SPLIT"}
        self.assertEqual(classify(target, target), "exact")
        self.assertEqual(classify(None, target), "invalid")
        self.assertEqual(classify(alt, target), "action")
        self.assertEqual(classify({**alt, "bytes": 12004}, target), "bytes+action")
        self.assertTrue(reversal(target, alt, target))
        self.assertFalse(reversal(target, {**alt, "files": 2}, target))
        self.assertFalse(reversal(alt, target, target))
        self.assertTrue(
            reversal(
                {"files": 3, "bytes": 12},
                {"files": 2, "bytes": 12},
                {"files": 3, "bytes": 12},
            )
        )

    def test_boundary_no_policy(self):
        rows = [["12", "000"], ["3"], ["0"]]
        self.assertEqual(measure(rows), Facts(3, 12003))
        for last, relation in [("002", "above"), ("003", "equal"), ("004", "below")]:
            facts = measure(rows, ["12", last])
            self.assertEqual(facts, Facts(3, 12003, relation))
            self.assertNotRegex(str(facts.fields()), "SHIP|SPLIT")
        for bad in ([], ["1b"], ["1234"], ["999"] * 7):
            with self.assertRaises(ValueError):
                measure(rows, bad)

    def test_swap_one_fact(self):
        self.assertEqual(swap(Facts(6, 3321)), Facts(5, 3321))
        self.assertEqual(swap(Facts(6, 3321, "above")), Facts(6, 3321, "below"))
        self.assertEqual(swap(Facts(6, 3321, "below")), Facts(6, 3321, "above"))

    def test_cap_must_be_one_user_header(self):
        text = prompt(1234567)
        self.assertEqual(text[slice(*cap_span(text))], "1234567")
        self.assertIsNone(cap_span(prompt()))
        for bad in ("00", "-5", "1.5", "9" * 19, "1\nByte cap: 2"):
            with self.assertRaises(ValueError):
                cap_span(text.replace("1234567", bad))

    def test_strict_raw_answer(self):
        good = '{"files":3,"bytes":12003,"action":"SHIP"}'
        self.assertEqual(
            parse(good, True), {"files": 3, "bytes": 12003, "action": "SHIP"}
        )
        for bad in (
            good.replace("12003", "12000+3"),
            good.replace("12003", "true"),
            good.replace("12003", '12003,"bytes":12003'),
            good.replace("SHIP", "YES"),
            "comment\n" + good,
            good.replace(',"action":"SHIP"', ""),
        ):
            self.assertIsNone(parse(bad, True))
        self.assertIsNone(parse(good))
