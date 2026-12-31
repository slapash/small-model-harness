"""Replay the public Field v1 scores, not inference or grading of private text."""

import json
import unittest
from collections import Counter
from pathlib import Path

from . import field_score as score
from .field import ARMS, digest

ROOT = Path(__file__).resolve().parents[2] / "fails" / "field_v1"
SIZES = {
    "simple": 100,
    "multiple": 100,
    "irrelevant": 100,
    "apple": 7,
    "tau": 14,
    "ifeval": 12,
    "multi": 3,
}


def load(name):
    return json.loads((ROOT / f"{name}.json").read_text(encoding="utf-8"))


class FieldArchive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = load("rows")
        cls.report = load("result")

    def test_coverage(self):
        self.assertEqual(
            {k: len(v) for k, v in self.rows.items()}, {**SIZES, "tau_tasks": 5}
        )
        self.assertEqual(digest(self.rows), self.report["anonymous_digest"])
        for k, n in SIZES.items():
            arms = score.CHAT if k in ("ifeval", "multi") else ARMS
            items = self.rows[k]
            # This detects copied receipts, not duplicate prompts: IDs are private.
            self.assertEqual(len({digest(x) for x in items}), n, k)
            for item in items:
                self.assertEqual(set(item), set(arms))
        self.assertEqual(sum(len(item) for k in SIZES for item in self.rows[k]), 993)

    def check_summary(self, items, arms, expected):
        actual = score.summarize(items, arms)
        for arm in arms:
            # Python versions differ in floating-point summation for elapsed time.
            self.assertAlmostEqual(
                actual[arm]["seconds"], expected[arm]["seconds"], places=8
            )
            actual[arm]["seconds"] = expected[arm]["seconds"]
        self.assertEqual(actual, expected)
        return {a: actual[a]["ok"] for a in arms}

    def test_paired_results_and_gate(self):
        groups = {k: self.rows[k] for k in ("simple", "multiple", "irrelevant")}
        groups["required"] = groups["simple"] + groups["multiple"]
        groups["all"] = groups["required"] + groups["irrelevant"]
        counts = {
            k: self.check_summary(v, ARMS, self.report["bfcl"][k])
            for k, v in groups.items()
        }
        self.assertEqual(counts["all"], {"stock": 252, "rules": 103, "agent": 86})
        self.assertIs(score.passes(counts), self.report["gate"])
        self.assertIs(self.report["gate"], False)

    def test_transfer(self):
        transfer = self.report["transfer"]
        for k in ("apple", "tau", "ifeval", "multi"):
            arms = score.CHAT if k in ("ifeval", "multi") else ARMS
            self.check_summary(self.rows[k], arms, transfer[k])
        tasks = self.rows["tau_tasks"]
        for row in tasks:
            self.assertEqual(set(row), set(ARMS))
        self.assertEqual(
            {"n": len(tasks), **{a: sum(t[a] for t in tasks) for a in ARMS}},
            transfer["tau_tasks"],
        )

    def test_required_call_stages(self):
        stages = load("stages")
        self.assertEqual(set(stages), {"simple", "multiple"})
        for k, entries in stages.items():
            for entry, row in zip(entries, self.rows[k], strict=True):
                self.assertEqual(entry["emit"], row["agent"]["call"])
                self.assertEqual(entry["ok"], row["agent"]["ok"])
                if entry["emit"]:
                    self.assertEqual(entry["pick"], "right")
        all_calls = stages["simple"] + stages["multiple"]
        self.assertEqual(
            Counter(x["pick"] for x in all_calls),
            {"right": 171, "wrong": 4, "none": 25},
        )
        self.assertEqual([sum(x[k] for x in all_calls) for k in ("emit", "ok")], [6, 5])

    def test_resumed_batches(self):
        log = load("batches")
        self.assertEqual(log["sha"], self.report["raw_sha256"])
        self.assertEqual(self.report["source"], score.SOURCE)
        batches = log["batches"]
        self.assertEqual(
            [(b["count"], b["rc"]) for b in batches], [(116, 124), (159, 124), (76, 0)]
        )
        # One job per tool question, but a separate job for each chat condition.
        jobs = sum(
            n * (len(score.CHAT) if k in ("ifeval", "multi") else 1)
            for k, n in SIZES.items()
        )
        self.assertEqual(jobs, 351)
        self.assertEqual(sum(b["count"] for b in batches), jobs)
        first = batches[0]["run"]
        self.assertEqual(first["identity"]["trainable"], 0)
        for batch in batches:
            run = batch["run"]
            self.assertEqual(run["source"], score.SOURCE)
            self.assertEqual(run["identity"], first["identity"])
            self.assertEqual(run["probe"], first["probe"])
            self.assertEqual(
                run["workers"], 2 if run["parallel"] < 2 * run["solo"] else 1
            )
