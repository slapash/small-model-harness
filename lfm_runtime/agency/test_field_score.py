"""Contract tests for scoring a sealed field panel, with no need for a GPU."""

import unittest

from . import field_score as s


class ScoreTests(unittest.TestCase):
    def test_discordant(self):
        p = s.paired([False] * 6 + [True], [True] * 7)
        self.assertEqual((p["fixed"], p["broken"], p["p_exact"]), (6, 0, 0.03125))
        self.assertEqual(s.paired([True], [True])["p_exact"], 1)
        self.assertEqual(s.paired([True, False], [False, True])["broken"], 1)
        with self.assertRaises(ValueError):
            s.paired([True], [])

    def test_gate(self):
        d = {
            "all": {"stock": 150, "rules": 155, "agent": 156},
            "simple": {"stock": 99, "agent": 98},
            "multiple": {"stock": 30, "agent": 33},
        }
        self.assertFalse(s.passes(d))
        d["simple"]["agent"] = 99
        self.assertTrue(s.passes(d))
        d["all"]["agent"] = 155
        self.assertFalse(s.passes(d))

    def test_blind(self):
        records = {
            "mc:0:stock": {"text": "a", "trace": {"eos": False}},
            "mc:0:reminder": {"text": "b", "trace": {"eos": True}},
        }
        chats = [("multi", "mc:0", [{"content": "q"}], ["criterion"])]
        exam, key = s.hide(chats, records)
        self.assertNotIn("stock", str(exam))
        marks = {x: True for x in exam}
        got = s.reveal(chats, records, exam, key, marks)
        self.assertEqual(got, {"mc:0:stock": False, "mc:0:reminder": True})
        with self.assertRaises(ValueError):
            s.reveal(chats, records, exam, key, {})
        records["mc:0:stock"]["text"] = "tampered"
        with self.assertRaises(ValueError):
            s.reveal(chats, records, exam, key, marks)

    def test_telemetry(self):
        r = {
            "seconds": 1,
            "completion": 256,
            "prompt": 17,
            "trace": {"eos": False, "prompt": 17, "completion": 256},
            "arm": "stock",
            "text": "",
        }
        self.assertEqual(s.telemetry(r, 256)["cap"], True)
        for k, v in [("seconds", float("nan")), ("prompt", -1), ("completion", 257)]:
            with self.assertRaises(ValueError):
                s.telemetry({**r, k: v}, 256)

    def test_no_partial(self):
        with self.assertRaises(ValueError):
            s.check([], [], s.SOURCE)
