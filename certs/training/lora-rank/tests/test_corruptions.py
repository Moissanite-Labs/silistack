"""Attack serialized records without relying on the regeneration check."""

import sys
import unittest
from collections import Counter
from copy import deepcopy
from fractions import Fraction as Q
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.certificates import dump, encode, verify
from src.exact import rational
from verify import DATA, parse, read_records


def leaves(obj, path=()):
    if type(obj) in (dict, list):
        for k in (obj if type(obj) is dict else range(len(obj))):
            yield from leaves(obj[k], (*path, k))
    else:
        yield path, obj


def attacks(record):
    keys = ["claims"] if "claims" in record else [
        "delta", "merged", "base_y", "exact_y", "merged_y", "fused_y"]
    for field in keys:
        for path, value in leaves(record[field], (field,)):
            altered = deepcopy(record)
            parent = altered
            for k in path[:-1]:
                parent = parent[k]
            parent[path[-1]] = encode(rational(value) + 1)
            yield "numeric", dump(altered)
    for field in record:
        yield "missing", dump({k: v for k, v in record.items() if k != field})
    yield "unknown", dump(dict(record, extra=0))
    yield "tag", dump(dict(record, kind=record["kind"] + "?"))
    text = dump(record)
    yield "duplicate", '{"kind":"fake",' + text[1:]
    yield "truncated", text[:-1]
    yield "trailing", text + "0"
    for replacement in ("null", "false", "NaN", "Infinity", "1e0", "[]"):
        yield "type", text.replace(dump(record["kind"]), replacement, 1)


class Corruptions(unittest.TestCase):
    def test_reject_bad_records(self):
        seen, totals = set(), Counter()
        for record in read_records(DATA):
            verify(record)
            for category, line in attacks(record):
                with self.subTest(kind=record["kind"], category=category, index=totals.total()):
                    self.assertNotIn(line, seen)
                    seen.add(line)
                    with self.assertRaises(ValueError):
                        verify(parse(line))
                totals[category] += 1
        self.assertGreaterEqual(totals["numeric"], 500)
        print(f"corruptions={len(seen)} numeric={totals['numeric']}")

    def test_indistinguishable_python_values(self):
        # JSON true and 1 compare equal in Python. Neither may replace the other.
        row = next(read_records(DATA))
        row["claims"]["rank"]["rank"] = True
        with self.assertRaises(ValueError):
            verify(row)
        for bad in (True, 1.0, "1", "2/2", "-0/5", "01/3", "0.2", "1/0",
                    "1/-2", "1/02", "1/2\n", "1 /2", "１/2", [], {}):
            with self.assertRaises(ValueError):
                rational(bad)
        self.assertEqual(rational("-1/2"), Q(-1, 2))

    def test_record_limits(self):
        for invalid in ("", "0" * 1_000_001, "[" * 4096 + "]" * 4096,
                        '{"x":1,"x":1}', '{"a":{"x":0,"x":0}}'):
            with self.assertRaises(ValueError):
                parse(invalid)


if __name__ == "__main__":
    unittest.main()
