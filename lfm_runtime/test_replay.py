import json
import unittest
from pathlib import Path

from .replay import check, parse


class Replay(unittest.TestCase):
    def test_exact_integers(self):
        self.assertEqual(parse('{"bytes":345,"files":1}'), {"files": 1, "bytes": 345})
        for value in [
            "true",
            "1.0",
            "1+2",
            '"1"',
            '1,"bytes":2',
            '1,"other":3',
            '1,\n"x":2',
        ]:
            self.assertIsNone(parse('{"files":1,"bytes":' + value + "}"))
        self.assertIsNone(parse('{"files":1,\n"bytes":1}'))
        self.assertIsNone(parse('{"files":1}'))

    def test_tampering(self):
        here = Path(__file__).resolve().parent
        files = {
            p.name: p.stat().st_size
            for p in (here.parent / "internals/weights").glob("*.safetensors")
        }
        source = (here / "evidence/full-sum.json").read_text()
        check(json.loads(source), "sum", files)
        for key, value in [
            ("raw", "123"),
            ("limit", 1),
            ("delta_max", 0),
            ("finish", "length"),
            ("recipient", "bad"),
        ]:
            r = json.loads(source)
            r["calls"][1][key] = value
            with self.subTest(key=key), self.assertRaises(AssertionError):
                check(r, "sum", files)
        with self.assertRaises(AssertionError):
            check(json.loads(source), "sum", {**files, "more.safetensors": 42})
