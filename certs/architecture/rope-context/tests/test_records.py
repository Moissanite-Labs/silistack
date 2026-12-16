"""Adversarial record edits tested against the checker before corpus hashing."""

from copy import deepcopy
from fractions import Fraction
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import verify


def packed(row):
    return (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode("ascii")


def perturb(record, path, delta=1):
    """Change one exact number while keeping the encoding canonical."""
    edited = deepcopy(record)
    obj = edited
    for key in path[:-1]:
        obj = obj[key]
    last = path[-1]
    value = Fraction(obj[last]) + delta
    obj[last] = int(value) if value.denominator == 1 else str(value)
    return packed(edited)


def corruptions(records):
    examples = {}
    for row in records:
        kind = row["kind"]
        examples.setdefault(kind, row)
        if kind == "exact":
            for key in ("direct", "relative", "shifted", "norm_q", "norm_k", "m", "n"):
                yield perturb(row, (key,))
            for key in ("q", "k", "rq", "b", "joint", "split"):
                yield perturb(row, (key, -1))
            for path in (("blocks", 0, 0), ("blocks", 2, 1), ("h", 0)):
                yield perturb(row, path)
        elif kind == "fixed":
            for key in ("q", "k"):
                yield perturb(row, (key, -1), 7)
            for key in ("rq", "rk", "cm", "cn"):
                yield perturb(row, (key, -1))
            for key in ("rq", "rk"):
                yield perturb(row, (key, 0), -1)
            for delta in (1, -(1 << 32)):
                yield perturb(row, ("score",), delta)
        elif kind == "scaling":
            for path in (("ntk", 3), ("ntk", 8), ("yarn", 0), ("yarn", -1),
                         ("ramp", 0), ("ramp", 4), ("ramp", -1), ("ratio",)):
                yield perturb(row, path, Fraction(1, 1001))
        elif kind == "batch":
            for path in (("norm",), ("base", 0, 2), ("translated", 2, 1), ("q", 1, 0)):
                yield perturb(row, ("batches", 0, *path))
        elif kind == "obstruction":
            yield perturb(row, ("values", 0))
            yield perturb(row, ("values", -1))
    for row in examples.values():
        raw = packed(row)
        yield raw[:-1]
        yield raw[:-4] + b"\n"
        yield b'{"kind":"other",' + raw[1:]
        yield b" " + raw
        yield raw[:3] + b"\xff" + raw[3:]
        yield packed(dict(row, unknown=1))
        omitted = dict(row)
        omitted.pop("kind")
        yield packed(omitted)
        numeric = next(key for key in row if key not in ("kind", "name"))
        for value in (True, 1.0, "2/4"):
            yield packed(dict(row, **{numeric: value}))


class RecordTests(unittest.TestCase):
    def test_corruptions(self):
        rows = [json.loads(raw) for raw in verify.DATA.read_bytes().splitlines()]
        seen = set()
        for line in corruptions(rows):
            self.assertNotIn(line, seen)
            seen.add(line)
            with self.assertRaises(ValueError, msg=f"accepted corruption {len(seen)}"):
                verify.check(line)
        self.assertEqual(len(seen), 1024)
        print(f"corruptions rejected={len(seen)} accepted=0")

    def test_semantic_checks_and_corpus_binding(self):
        self.assertEqual(verify.verify(), verify.COUNTS)
        lines = verify.DATA.read_bytes().splitlines(keepends=True)
        # A new common shift is mathematically valid but changes this dataset.
        shifted = perturb(json.loads(lines[0]), ("shift",))
        self.assertEqual(verify.check(shifted), verify.check(lines[0]))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "records.jsonl"
            for variant in ([shifted, *lines[1:]], lines[:2], [lines[0], lines[0]]):
                path.write_bytes(b"".join(variant))
                with self.assertRaises(ValueError):
                    verify.verify(path)

    def test_malformed(self):
        for line in (b"", b"null\n", b'{"kind":NaN}\n', b"["*2000 + b"]"*2000,
                     b"a"*(verify.LIMIT+1), b"1e500\n", b'{"kind":{}}\n'):
            with self.assertRaises(ValueError):
                verify.check(line)


if __name__ == "__main__":
    unittest.main()
