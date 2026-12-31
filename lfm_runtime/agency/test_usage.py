import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import control


class Usage(unittest.TestCase):
    def test_private_usage(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "calls"
            with patch.dict(os.environ, {"LFM_USAGE_LOG": str(f)}):
                for _ in range(2):
                    control.log_usage(
                        {
                            "prompt": 19,
                            "completion": 2,
                            "selected": "private",
                            "state": "pending",
                            "finish": "stop",
                            "raw": "secret",
                        }
                    )
                self.assertEqual(f.stat().st_mode & 0o777, 0o600)
                events = [json.loads(s) for s in f.read_text().splitlines()]
                self.assertEqual(len(events), 2)
                self.assertEqual(events[1]["prompt"], 19)
                self.assertNotIn("secret", str(events))
                self.assertNotIn("private", str(events))
