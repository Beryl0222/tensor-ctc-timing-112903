from pathlib import Path
import json
import unittest

import numpy as np


class ExchangeTests(unittest.TestCase):
    def test_exchange_bundle(self):
        path = Path(__file__).resolve().parents[1] / "inputs" / "exchange.json"
        bundle = json.loads(path.read_text(encoding="utf-8"))
        symbols = bundle["symbols"]
        entries = bundle["transcriptions"]
        self.assertEqual(entries[0]["text"], entries[1]["text"])
        self.assertEqual(entries[0]["text"][0], entries[0]["text"][1])
        self.assertLess(max(entries[0]["windows"][1][0], entries[1]["windows"][1][0]),
                        min(entries[0]["windows"][1][1], entries[1]["windows"][1][1]))
        frames = {i: row for shard in bundle["shards"] for i, row in shard["frames"]}
        self.assertEqual(sorted(frames), list(range(7)))
        self.assertTrue(all(len(row) == len(symbols) for row in frames.values()))
        self.assertNotIn("body", bundle["shard_versions"][0]["visible"])
        self.assertEqual(sorted(i for part in bundle["resplit"] for i in part["use"]), [0, 1, 2, 3])
        self.assertEqual(bundle["edits"][1]["changes"][0]["window"], bundle["edits"][2]["changes"][0]["window"])
        self.assertIsNone(entries[2]["windows"])
        self.assertEqual(entries[2]["text"], entries[4]["text"])
        self.assertEqual(bundle["edits"][-1]["changes"][0]["entry"], entries[4]["id"])
