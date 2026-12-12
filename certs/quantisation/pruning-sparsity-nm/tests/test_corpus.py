"""End-to-end integrity, stream framing and schema tests."""

import json
import sys
import tempfile
import unittest
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import corpus
import verify


class CatalogueTests(unittest.TestCase):
    def test_regeneration(self):
        data = "".join(corpus.line(row) + "\n" for row in corpus.records()).encode("ascii")
        self.assertEqual(data, corpus.DATA.read_bytes())

    def test_counts(self):
        counts = verify.verify(corpus.DATA)
        self.assertEqual(counts, dict(mask=80, illegal=12, obs=96, policy=2, ridge=1, drift=2))
        records = map(json.loads, corpus.DATA.read_bytes().splitlines())
        gaps = [F(o["gap"]) for o in records if o["kind"] == "obs"]
        self.assertEqual(sum(x > 0 for x in gaps), 92)
        self.assertEqual(sum(x == 0 for x in gaps), 4)

    def test_framing(self):
        data = corpus.DATA.read_bytes()
        lines = data.splitlines(keepends=True)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad.jsonl"
            for bad in (data[:-1], data + lines[-1], lines[0] + data,
                        lines[1] + lines[0] + b"".join(lines[2:]), b"".join(lines[:-1]),
                        b"", b" " * (verify.LIMIT + 1) + data):
                path.write_bytes(bad)
                with self.assertRaises(ValueError):
                    verify.verify(path)

    def test_record_framing(self):
        key = next(verify.catalogue())
        raw = corpus.DATA.read_bytes().splitlines(keepends=True)[0]
        for bad in (b"\xff", b"\x00" + raw, raw[:-1], raw[:-1] + b"\r\n", raw + b" ",
                    raw.replace(b'"n":1', b'"n":true'), raw.replace(b'"n":1', b'"n":NaN'),
                    raw.replace(b'"n":1', b'"n":1.0'), b'{"n":1,' + raw[1:],
                    b'{"extra":0,' + raw[1:], b"[" * 2048 + b"]" * 2048, b"null"):
            with self.assertRaises(ValueError):
                verify.check(bad, key)

    def test_bad_fraction(self):
        key = ("obs", "band", 4, (0,))
        for value in (True, 1, 0.5, "0.5", "1e9999", "1/0", "2/4", "-0", "9"*100):
            row = dict(kind="obs", delta=[value, "0", "0", "0"])
            with self.assertRaises(ValueError):
                verify.check(corpus.line(row).encode("ascii") + b"\n", key)


if __name__ == "__main__":
    unittest.main()
