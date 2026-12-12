"""Corrupt claims, inputs and the envelope of the canonical transcript."""

import hashlib
import json
import sys
import unittest
from fractions import Fraction
from io import BytesIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import verify

# Two independent numeric fields for every record family.
FIELDS = {
    "projection": ("partials", "output"),
    "fixed_point": ("x", "output"),
    "stale_shard": ("row_order", "faulty"),
    "repeated_bias": ("bias", "faulty"),
    "allreduce": ("ring_sent", "sum"),
    "attention": ("denominators", "numerators"),
    "truncated_ring": ("bad_chunk", "observed"),
    "forged_bandwidth": ("claimed", "lower_bound"),
    "rounding": ("scores", "winner"),
    "reproducible": ("orders", "bit_difference"),
}


def change(value, delta):
    if isinstance(value, list):
        return [change(value[0], delta), *value[1:]]
    if type(value) is int:
        return value + delta
    return str(Fraction(value) + Fraction(delta, 1 << 75))


def corruptions(row):
    for field in FIELDS[row["kind"]]:
        for delta in (-1, 1):
            yield verify.encode({**row, field: change(row[field], delta)})
        yield verify.encode({**row, field: False})
        yield verify.encode({k: v for k, v in row.items() if k != field})
    yield verify.encode(dict(row, extra=0))
    # Duplicate key whose first occurrence would disappear in a permissive parser.
    yield b'{"kind":null,' + verify.encode(row)[1:]


class CorruptionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lines = tuple(verify.encode(row) for row in verify.records())
        cls.payload = verify.DEFAULT.read_bytes()

    def test_pristine_corpus(self):
        verify.check_stream(BytesIO(self.payload), self.lines)
        self.assertEqual(len(self.lines), 71)

    def test_record_corruptions(self):
        seen = set()
        for i, line in enumerate(self.lines):
            row = json.loads(line)
            for bad in corruptions(row):
                candidate = b"".join((*self.lines[:i], bad, *self.lines[i + 1:]))
                seen.add(hashlib.sha256(candidate).digest())
                with self.assertRaisesRegex(ValueError, f"record {i + 1} differs"):
                    verify.check_stream(BytesIO(candidate), self.lines)
        self.assertEqual(len(seen), 710)

    def test_stream_corruptions(self):
        a, b, *tail = self.lines
        data = self.payload
        attacks = (b"", data[:-1], data + b"\n", data + a, data[len(a):],
                   b + a + b"".join(tail), b"\xff" + data, b"[" * 1000000)
        self.assertEqual(len(set(attacks)), 8)
        for payload in attacks:
            with self.assertRaises(ValueError):
                verify.check_stream(BytesIO(payload), self.lines)


if __name__ == "__main__":
    unittest.main()
