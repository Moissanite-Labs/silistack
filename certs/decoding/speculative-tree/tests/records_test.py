"""Check record boundaries, authentication scope and reported corpus totals."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import records


class RecordTests(unittest.TestCase):
    def test_limit(self):
        case = {"alpha": "1/2", "k": 3}
        line = records.issue("chain", case)
        with patch.object(records, "MAX_LINE", len(line)):
            self.assertEqual(records.issue("chain", case), line)
            self.assertEqual(records.verify(line), "chain")
        with patch.object(records, "MAX_LINE", len(line) - 1):
            with self.assertRaises(ValueError):
                records.issue("chain", case)
            with self.assertRaises(ValueError):
                records.verify(line)

    def test_stream(self):
        line = records.issue("chain", {"alpha": "1", "k": 128})
        with TemporaryDirectory() as directory:
            path = Path(directory) / "cases"
            path.write_bytes(b"")
            with self.assertRaises(ValueError):
                records.verify_file(path)
            path.write_bytes(line + line)
            self.assertEqual(records.verify_file(path), {"chain": 2})
            path.write_bytes(line + line[:-1])
            with self.assertRaisesRegex(ValueError, "line 2"):
                records.verify_file(path)

    def test_inputs(self):
        for p in (["1/1"], ["1.0"], ["00"], [True], [1], ["1"] + ["0"] * 64):
            with self.assertRaises(ValueError):
                records.issue("coupling", {"p": p, "q": p})
        for kind, case in (("obstruction", {"name": "unknown"}), ("chain", None),
                           ("attention", {"tokens": [2**64], "parents": [-1], "masks": [1]})):
            with self.assertRaises(ValueError):
                records.issue(kind, case)

    def test_corpus_totals(self):
        self.assertEqual(records.verify_file(records.CORPUS), {
            "coupling": 228, "chain": 35, "allocation": 16, "attention": 16, "obstruction": 5})
        with records.CORPUS.open("rb") as stream:
            rows = [json.loads(line) for line in stream]
        masks = [r for r in rows if r["kind"] == "attention"]
        self.assertEqual(sum(len(r["proof"]["leaves"]) for r in masks), 71)
        self.assertEqual(sum(len(r["proof"]["continuations"]) for r in masks), 151)
        self.assertEqual(sum(r["input"]["masks"][i].bit_count()
                             for r in masks for i in r["proof"]["leaves"]), 245)
        opts = [r["proof"] for r in rows if r["kind"] == "allocation"]
        self.assertEqual(sum(a["optimum"] == a["upper"] for a in opts), 10)


if __name__ == "__main__":
    unittest.main()
