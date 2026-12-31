import unittest

from .bench import dev, meets, native
from .router import parse, propose, valid


class Scoring(unittest.TestCase):
    def test_stock_format(self):
        fs = next(iter(dev()))[3]
        raw = "<tool_call>\n<function=lookup_ticket>\n<parameter=entry_id>\n27\n</parameter>\n</function>\n</tool_call>"
        self.assertEqual(native(raw, fs), ("lookup_ticket", {"entry_id": 27}))
        for bad in (
            raw[:-2],
            raw + raw,
            raw.replace("</function>", "<parameter=entry_id>4</parameter></function>"),
        ):
            self.assertIs(native(bad, fs), False)
        self.assertFalse(meets("simple", {"a": {"x": [1]}}, ("a", {"x": True})))

    def test_property_not_keyword(self):
        fs = next(iter(dev()))[3]
        f = fs[2]
        self.assertTrue(valid(f, {"pattern": "foo"}, "search foo"))
        f["parameters"]["properties"]["pattern"]["pattern"] = "^foo"
        self.assertFalse(valid(f, {"pattern": "foo"}, "search foo"))

    def test_explicit_parameters(self):
        f = next(iter(dev()))[3][0]
        f["parameters"]["properties"]["offset"] = {"type": "integer"}
        self.assertEqual(
            propose(None, 'read file path="sky.txt" offset=19', [f], {}),
            (f, {"path": "sky.txt", "offset": 19}),
        )
        self.assertIsNone(
            propose(None, 'read file path="sky.txt" offset=19 offset=20', [f], {})
        )

    def test_nan(self):
        with self.assertRaises(ValueError):
            parse('{"x":NaN}')
