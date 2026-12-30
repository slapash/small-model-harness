"""Development smoke tests for B3-T (disjoint bakery_dev fixtures only; no eval gold).

Covers oracle independent replay, cheap controls, disable-to-rule baseline, schema binder,
and scorer rejection of wrong / missing / duplicate / malformed prediction records.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from oracle import gold_action
from policies import (
    constant_wait_predict,
    nearest_predict,
    position_first_tool_predict,
    rule_predict,
)
from public import (
    bind_exemplar,
    canonical_action,
    identity_binding,
    render_public_prompt,
    shuffled_binding,
    validate_action,
)
from verify_replay import verify_gold

DATA = BASE / "data"


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")


class DevSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev_inputs = read_jsonl(DATA / "dev_smoke_inputs.jsonl")
        cls.dev_gold = read_jsonl(DATA / "dev_smoke_gold.jsonl")
        cls.gold_by_token = {r["case_token"]: r for r in cls.dev_gold}
        cls.token_by_family = {r["family"]: r["case_token"] for r in cls.dev_gold}

    def test_dev_oracle_replay_and_artifact_separation(self):
        self.assertEqual(len(self.dev_inputs), 6)
        self.assertEqual(len(self.dev_gold), 6)
        self.assertEqual({r["family"] for r in self.dev_gold}, {
            "lookup_missing", "wait_pending", "compare_ready", "no_call",
            "clarify_ambiguous", "stale_lookup",
        })
        for row in self.dev_inputs:
            state = row["public_state"]
            self.assertEqual(set(state.keys()), {"request", "catalog", "events"})
            self.assertNotIn("gold", json.dumps(state))
            self.assertNotIn("split", json.dumps(state))
            gold = self.gold_by_token[row["case_token"]]["gold"]
            ok, expected = verify_gold(state, gold)
            self.assertTrue(ok, (row["case_token"], gold, expected))
            self.assertEqual(gold, gold_action(state))
            self.assertTrue(validate_action(state, gold)["valid"])
        # Independent replay rejects a tampered gold label.
        tampered = dict(self.gold_by_token[self.dev_inputs[0]["case_token"]]["gold"])
        tampered = {"kind": "WAIT"} if tampered.get("kind") != "WAIT" else {"kind": "NO_CALL"}
        ok, _ = verify_gold(self.dev_inputs[0]["public_state"], tampered)
        self.assertFalse(ok)

    def test_dev_rule_and_cheap_controls_verified(self):
        accepted_rule = 0
        exact_rule = 0
        accepted_constant = 0
        exact_constant = 0
        accepted_position = 0
        exact_position = 0
        for row in self.dev_inputs:
            state = row["public_state"]
            gold = self.gold_by_token[row["case_token"]]["gold"]
            for predict, counters in (
                (rule_predict, "rule"),
                (constant_wait_predict, "constant"),
                (position_first_tool_predict, "position"),
            ):
                action = predict(state)
                val = validate_action(state, action)
                exact = val["valid"] and canonical_action(action) == canonical_action(gold)
                if counters == "rule":
                    accepted_rule += int(val["valid"])
                    exact_rule += int(exact)
                elif counters == "constant":
                    accepted_constant += int(val["valid"])
                    exact_constant += int(exact)
                else:
                    accepted_position += int(val["valid"])
                    exact_position += int(exact)
        self.assertEqual((accepted_rule, exact_rule), (6, 6))
        self.assertEqual((accepted_constant, exact_constant), (1, 1))
        self.assertEqual((accepted_position, exact_position), (2, 2))

    def test_dev_disable_to_baseline_and_binder(self):
        for row in self.dev_inputs:
            state = row["public_state"]
            rule_action = rule_predict(state)
            disabled_action, meta = nearest_predict(state, [], disabled=True)
            self.assertTrue(meta["fallback_used"])
            self.assertEqual(meta["index_size"], 0)
            self.assertEqual(canonical_action(disabled_action), canonical_action(rule_action))
            disabled_nonempty, meta2 = nearest_predict(state, [{"exemplar_id": "x", "family": "f",
                                                                 "features": [], "kind": "non_call",
                                                                 "non_call": "WAIT", "binding_map": identity_binding()}],
                                                        disabled=True)
            self.assertTrue(meta2["disabled"])
            self.assertEqual(canonical_action(disabled_nonempty), canonical_action(rule_action))

        # Common schema binder: identity vs shuffled target roles on compare tool params.
        dev_state = self.dev_inputs[2]["public_state"]
        base_ex = {
            "exemplar_id": "ex", "family": "f", "kind": "call",
            "tool_operation": "compare_dependent",
            "tool_param_roles": ["record_id", "limit_id", "direction"],
        }
        a_id = bind_exemplar(dict(base_ex, binding_map=identity_binding()), dev_state)
        self.assertTrue(validate_action(dev_state, a_id)["valid"])
        a_shuf = bind_exemplar(dict(base_ex, binding_map=shuffled_binding()), dev_state)
        self.assertNotEqual(a_id["args"], a_shuf["args"])
        self.assertFalse(validate_action(dev_state, a_shuf)["valid"])

        # Public prompt contains no labels/gold and is JSON-ish text only.
        prompt = render_public_prompt(dev_state)
        self.assertIn("EVENT HISTORY", prompt)
        self.assertIn("REQUEST:", prompt)
        for banned in ("gold", "split", "oracle", "DEV03"):
            self.assertNotIn(banned.lower(), prompt.lower())

    def _dev_fixture(self, tmp):
        """Create complete eval-shaped dev scoring fixture (3 pairs x 2 worlds)."""
        inputs_path = tmp / "inputs.jsonl"
        gold_path = tmp / "gold.jsonl"
        write_jsonl(inputs_path, self.dev_inputs)
        gold_rows = []
        for i, row in enumerate(self.dev_inputs):
            g = self.gold_by_token[row["case_token"]]
            gold_rows.append({
                "case_token": row["case_token"],
                "pair_id": f"DEVPAIR{i // 2 + 1}",
                "world": "A" if i % 2 == 0 else "B",
                "split": "eval",
                "family": g["family"],
                "gold": g["gold"],
            })
        write_jsonl(gold_path, gold_rows)
        return inputs_path, gold_path

    def _raw(self, tmp, name="raw.jsonl", mutate=None):
        rows = []
        for row in self.dev_inputs:
            state = row["public_state"]
            rec = {
                "predictor": "dev",
                "case_token": row["case_token"],
                "first_response": rule_predict(state),
                "revision_triggered": False,
                "revised_response": None,
            }
            rows.append(rec)
        if mutate is not None:
            rows = mutate(rows)
        path = tmp / name
        write_jsonl(path, rows)
        return path

    def _run_scorer(self, inputs_path, gold_path, raw_path, out_path, expected_pairs=3):
        cmd = [
            sys.executable, str(BASE / "score.py"),
            "--inputs", str(inputs_path), "--gold", str(gold_path),
            "--raw", str(raw_path), "--predictor", "dev",
            "--out", str(out_path), "--expected-pairs", str(expected_pairs),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(BASE))
        result = None
        if Path(out_path).exists():
            result = json.loads(Path(out_path).read_text(encoding="utf-8"))
        return proc, result

    def test_dev_scorer_valid_and_revisions(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            inputs_path, gold_path = self._dev_fixture(tmp)
            raw_path = self._raw(tmp)
            out_path = tmp / "score.json"
            proc, res = self._run_scorer(inputs_path, gold_path, raw_path, out_path)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(res["complete"])
            self.assertEqual(res["n_rows"], 6)
            self.assertEqual(res["n_pairs"], 3)
            self.assertEqual(res["first"]["exact_rows"], 6)
            self.assertEqual(res["first"]["accepted_rows"], 6)
            self.assertEqual(res["first"]["invalid_rows"], 0)
            self.assertEqual(res["first"]["legal_but_wrong_rows"], 0)
            self.assertEqual(res["first"]["pair_both_correct"], 3)
            self.assertEqual(res["final"]["pair_both_correct"], 3)
            self.assertEqual(res["first"]["false_accept_rate_among_accepted"], 0.0)

            # Wrong legal-but-wrong response on compare-ready dev case: flip direction.
            def flip_direction(rows):
                for rec in rows:
                    row = next(r for r in self.dev_inputs if r["case_token"] == rec["case_token"])
                    if self.gold_by_token[rec["case_token"]]["family"] == "compare_ready":
                        action = dict(rec["first_response"])
                        self.assertEqual(action["kind"], "call")
                        action["args"] = list(action["args"])
                        action["args"][2] = "above" if action["args"][2] == "below" else "below"
                        rec["first_response"] = action
                return rows

            raw_wrong = self._raw(tmp, "raw_wrong.jsonl", flip_direction)
            out_wrong = tmp / "score_wrong.json"
            proc, res = self._run_scorer(inputs_path, gold_path, raw_wrong, out_wrong)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(res["complete"])
            self.assertEqual(res["first"]["exact_rows"], 5)
            self.assertEqual(res["first"]["legal_but_wrong_rows"], 1)
            self.assertEqual(res["first"]["accepted_rows"], 6)
            self.assertAlmostEqual(res["first"]["false_accept_rate_among_accepted"], 1 / 6)
            self.assertEqual(res["first"]["pair_both_correct"], 2)
            self.assertEqual(res["first"]["spurious_calls_on_no_call_or_clarify"], 0)

            # Wrong handle: use the other completed dev record for compare-ready.
            def wrong_handle(rows):
                for rec in rows:
                    if self.gold_by_token[rec["case_token"]]["family"] == "compare_ready":
                        action = dict(rec["first_response"])
                        self.assertEqual(action["kind"], "call")
                        action["args"] = list(action["args"])
                        action["args"][0] = "K-02"
                        rec["first_response"] = action
                return rows

            raw_handle = self._raw(tmp, "raw_handle.jsonl", wrong_handle)
            out_handle = tmp / "score_handle.json"
            proc, res = self._run_scorer(inputs_path, gold_path, raw_handle, out_handle)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(res["first"]["exact_rows"], 5)
            self.assertEqual(res["first"]["legal_but_wrong_rows"], 1)
            self.assertEqual(res["first"]["wrong_handle_rows"], 1)
            self.assertEqual(res["first"]["accepted_rows"], 6)
            self.assertEqual(res["first"]["pair_both_correct"], 2)

            # Validate one-repair path: rejected first response, then public-rule repair.
            def reject_then_repair(rows):
                for rec in rows:
                    row = next(r for r in self.dev_inputs if r["case_token"] == rec["case_token"])
                    if self.gold_by_token[rec["case_token"]]["family"] == "compare_ready":
                        bad = {"kind": "WAIT"}  # schema-valid but state-invalid on completed evidence
                        self.assertFalse(validate_action(row["public_state"], bad)["valid"])
                        rec["first_response"] = bad
                        rec["revision_triggered"] = True
                        rec["revised_response"] = rule_predict(row["public_state"])
                return rows

            raw_rev = self._raw(tmp, "raw_rev.jsonl", reject_then_repair)
            out_rev = tmp / "score_rev.json"
            proc, res = self._run_scorer(inputs_path, gold_path, raw_rev, out_rev)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(res["complete"])
            self.assertEqual(res["first"]["exact_rows"], 5)
            self.assertEqual(res["first"]["state_invalid_rows"], 1)
            self.assertEqual(res["first"]["invalid_rows"], 1)
            self.assertEqual(res["revised"]["attempted_rows"], 1)
            self.assertEqual(res["revised"]["exact_rows"], 1)
            self.assertEqual(res["final"]["exact_rows"], 6)
            self.assertEqual(res["final"]["pair_both_correct"], 3)
            self.assertEqual(res["final"]["invalid_rows"], 0)

    def test_dev_scorer_rejects_wrong_missing_duplicate_malformed(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            inputs_path, gold_path = self._dev_fixture(tmp)

            # Missing prediction record -> rejected as incomplete complete score.
            def drop(rows):
                return rows[:-1]

            p = self._raw(tmp, "missing.jsonl", drop)
            proc, res = self._run_scorer(inputs_path, gold_path, p, tmp / "missing_score.json")
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse(res["complete"])
            self.assertIn("incomplete", res["error"].lower())

            # Duplicate prediction record.
            def dup(rows):
                return rows + [rows[0]]

            p = self._raw(tmp, "dup.jsonl", dup)
            proc, res = self._run_scorer(inputs_path, gold_path, p, tmp / "dup_score.json")
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse(res["complete"])
            self.assertIn("duplicate", res["error"].lower())

            # Malformed JSON record.
            raw_ok = self._raw(tmp, "raw_ok.jsonl")
            p = tmp / "malformed_json.jsonl"
            text = raw_ok.read_text().splitlines()
            text[0] = text[0][:-10] + "{"  # break the first JSON object
            p.write_text("\n".join(text) + "\n")
            proc, res = self._run_scorer(inputs_path, gold_path, p, tmp / "malformed_score.json")
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse(res["complete"])
            self.assertIn("malformed", res["error"].lower())

            # Malformed prediction record (missing required field).
            def malformed_record(rows):
                del rows[0]["revision_triggered"]
                return rows

            p = self._raw(tmp, "malformed_record.jsonl", malformed_record)
            proc, res = self._run_scorer(inputs_path, gold_path, p, tmp / "malformed_record_score.json")
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse(res["complete"])

            # Incomplete/missing-input gold also rejected.
            gold_rows = read_jsonl(gold_path)
            gold_missing = tmp / "gold_missing.jsonl"
            write_jsonl(gold_missing, gold_rows[:-1])
            p = self._raw(tmp, "raw_for_gold_missing.jsonl")
            proc, res = self._run_scorer(inputs_path, gold_missing, p, tmp / "gold_missing_score.json")
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse(res["complete"])

    def test_strict_action_bindings_and_wrong_handle_accounting(self):
        # On dev compare-ready, swapping record/limit handles keeps schema valid if both IDs exist
        # but must be reported legal-but-wrong, not exact, unless gold roles equal.
        token = self.token_by_family["compare_ready"]
        state = next(r["public_state"] for r in self.dev_inputs if r["case_token"] == token)
        gold = self.gold_by_token[token]["gold"]
        self.assertEqual(gold["args"][:2], ["K-01", "T-01"])
        swapped = {"kind": "call", "tool": gold["tool"], "args": ["T-01", "K-01", gold["args"][2]]}
        val = validate_action(state, swapped)
        self.assertFalse(val["valid"])  # T-01 is a limit id in record role -> schema invalid
        # Same tool, wrong direction is legal but wrong.
        flip = {"kind": "call", "tool": gold["tool"], "args": [gold["args"][0], gold["args"][1],
                                                               "above" if gold["args"][2] == "below" else "below"]}
        self.assertTrue(validate_action(state, flip)["valid"])
        self.assertNotEqual(canonical_action(flip), canonical_action(gold))


if __name__ == "__main__":
    unittest.main(verbosity=2)
