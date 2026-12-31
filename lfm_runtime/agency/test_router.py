import unittest

from .router import emit, history, propose, rank, state, valid

LOOK = {
    "name": "mcp__archive__lookup",
    "description": "retrieve archived entry",
    "parameters": {
        "type": "object",
        "required": ["entry_id"],
        "properties": {"entry_id": {"type": "integer"}},
    },
}


def msg(text):
    return {"role": "user", "content": text}


def step(n, args, body, cid="c"):
    import json

    return [
        {
            "role": "assistant",
            "tool_calls": [
                {"id": cid, "function": {"name": n, "arguments": json.dumps(args)}}
            ],
        },
        {"role": "tool", "tool_call_id": cid, "content": json.dumps(body)},
    ]


class TestRouter(unittest.TestCase):
    def test_schema(self):
        for bad in [
            {},
            {"entry_id": True},
            {"entry_id": 1, "arg": 0},
            {"entry_id": "1"},
            {"entry_id": 1},
        ]:
            self.assertFalse(valid(LOOK, bad, "lookup 10"))
        self.assertTrue(valid(LOOK, {"entry_id": 10}, "lookup 10"))
        self.assertFalse(
            valid(dict(LOOK, parameters={"$ref": "https://example.org/schema"}), {}, "")
        )

    def test_unique_name_anchor(self):
        # A unique, non-verb schema token should not be overruled by a label prior.
        pool = [
            dict(LOOK, name="get_report", description="get report by id"),
            dict(LOOK, name="fetch_invoice", description="fetch invoice by id"),
        ]
        for order in (pool, pool[::-1]):
            self.assertEqual(
                propose(object(), "Retrieve invoice 47", order, {}),
                (pool[1], {"entry_id": 47}),
            )

    def test_many(self):
        pool = [
            dict(LOOK, name=f"other{i}", description="other") for i in range(200)
        ] + [LOOK]
        self.assertEqual(rank("retrieve archived entry", pool)[0], LOOK)
        self.assertEqual(
            propose(None, "lookup 10", [LOOK], {}), (LOOK, {"entry_id": 10})
        )
        self.assertIsNone(propose(None, "lookup 10 or 20", [LOOK], {}))

    def test_history(self):
        t = [
            msg("verify"),
            *step("run_tests", {}, {"exit_code": 0}),
            *step("patch", {}, {"success": True}, "d"),
        ]
        self.assertNotEqual(state(history(t)), "passed")
        self.assertEqual(
            state(history(t + step("run_tests", {}, {"exit_code": 0}, "e"))), "passed"
        )
        self.assertEqual(
            state(history(t + step("run_tests", {}, {"exit_code": 1}, "e"))), "failed"
        )
        self.assertNotEqual(
            state(
                history(
                    t
                    + step("run_tests", {}, {"status": "running", "exit_code": 0}, "e")
                )
            ),
            "passed",
        )
        with self.assertRaises(ValueError):
            history([t[0], t[2]])

    def test_policy(self):
        self.assertIsNone(emit(LOOK, {"entry_id": 10}, "lookup 10", [], set()))
        self.assertIsNotNone(
            emit(LOOK, {"entry_id": 10}, "lookup 10", [], {LOOK["name"]})
        )
        self.assertIsNone(
            emit(
                LOOK,
                {"entry_id": 10},
                "lookup 10",
                history(
                    [
                        msg("lookup 10"),
                        *step(LOOK["name"], {"entry_id": 10}, {"success": True}),
                    ]
                ),
                {LOOK["name"]},
            )
        )
