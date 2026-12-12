"""Attack the production stream comparator with semantic and structural edits."""

from fractions import Fraction
from io import BytesIO
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import verify


def forged(row):
    """Keep related claims consistent where possible, so local equality tests would pass."""
    match row["kind"]:
        case "duality":
            value = str(Fraction(row["lhs"]) + 1)
            return dict(row, lhs=value, rhs=value)
        case "batch":
            total, mean = row["sum"].copy(), row["mean"].copy()
            total[0] = str(Fraction(total[0]) + 7)
            mean[0] = str(Fraction(mean[0]) + 1)
            return dict(row, sum=total, mean=mean)
        case "revolve":
            visits = row["per_step"].copy()
            visits[0] += 1
            return dict(row, extra=sum(visits), dp_extra=sum(visits), per_step=visits,
                        t=max(visits), dp_t=max(visits))
        case "fixed":
            values = row["output"].copy()
            values[-1] ^= 1
            return dict(row, output=values)
        case "difference":
            return dict(row, central=row["exact"], central_error="0")
        case "stale":
            return dict(row, rhs=row["lhs"], residual="0")
        case "normalization":
            return dict(row, wrong=row["correct"])
        case "uniform":
            return dict(row, uniform=row["optimal"], gap=0)
        case _:
            raise ValueError("missing corruption strategy")


def attacks(row):
    line = verify.encode(row)
    yield verify.encode(forged(row))
    yield verify.encode(dict(row, id=row["id"] + "0"))
    yield verify.encode({k: v for k, v in row.items() if k != "kind"})
    yield verify.encode(dict(row, extra_field=False))
    yield b'{"id":false,' + line[1:]  # duplicate key, hidden by last-key-wins readers
    yield line[:-2] + b"\xff\n"


class Corruption(unittest.TestCase):
    def test_each_record(self):
        count = 0
        for row in verify.records():
            good = verify.encode(row)
            self.assertEqual(verify.check(BytesIO(good), (row,)), 1)
            variants = set(attacks(row))
            self.assertNotIn(good, variants)
            self.assertEqual(len(variants), 6)
            for bad in variants:
                with self.assertRaises(verify.RecordError):
                    verify.check(BytesIO(bad), (row,))
                count += 1
        self.assertEqual(count, 7986)
        print(f"rejected {count} record corruptions")

    def test_stream(self):
        rows = tuple(verify.records())
        with verify.CORPUS.open("rb") as stream:
            self.assertEqual(verify.check(stream, rows), 1331)
        a, b = map(verify.encode, rows[:2])
        for blob in (b"", a, b + a, a + a, a + b + b, a + b[:-1], a + b + b"\0",
                     a.replace(b"\n", b"\r\n") + b, b" " * 1000000):
            with self.assertRaises(verify.RecordError):
                verify.check(BytesIO(blob), rows[:2])


if __name__ == "__main__":
    unittest.main()
