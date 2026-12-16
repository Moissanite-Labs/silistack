"""Rebuild the product and scaling certificates with independent integer grids."""

import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


class Grid:
    """Use runs of integer significands at each binary shift."""

    def __init__(self, name, width, bits, last):
        self.name = name
        self.bits = bits
        self.unit = 1 << bits
        self.last = last
        self.significands = list(range(width))
        self.values = list(range(width))
        shift = 0
        while len(self.values) <= last:
            for mantissa in range(width, 2 * width):
                if len(self.values) <= last:
                    self.significands.append(mantissa)
                    self.values.append(mantissa << shift)
            shift += 1
        self.maximum = Fraction(self.values[-1], self.unit)
        # Include one hypothetical successor for non-saturating nearest searches.
        self.candidates = self.values + [2 * self.values[-1] - self.values[-2]]

    def nearest(self, q, sat):
        """Full search. Compare absolute errors on a common integer grid."""
        n = abs(q.numerator) * self.unit
        d = q.denominator
        points = self.values if sat else self.candidates
        code = min(range(len(points)), key=lambda c: (abs(n - d * points[c]), c % 2))
        return code + (128 if q < 0 else 0)


E4 = Grid("E4M3FN", 8, 9, 126)
E5 = Grid("E5M2", 4, 16, 123)
FORMATS = E4, E5


def scaling():
    values = [Fraction(n, 1 << k) for k in (0, 24, 40) for n in (4, -3, 2, -1)]
    values += [Fraction(0)] * 4 + [Fraction(1, 3), Fraction(-1, 7)]
    for fmt in FORMATS:
        for size in (18, 4, 1):
            lost = 0
            for start in range(0, len(values), size):
                xs = values[start:start + size]
                peak = max(map(abs, xs))
                s = Fraction(1)
                while s * fmt.maximum < peak:
                    s *= 2
                while peak and s * fmt.maximum >= 2 * peak:
                    s /= 2
                require(not peak or s * fmt.maximum / 2 < peak <= s * fmt.maximum, "scale")
                codes = [fmt.nearest(x / s, False) for x in xs]
                restored = [(-1 if c >= 128 else 1) * s * fmt.values[c % 128] / fmt.unit
                            for c in codes]
                for x, y in zip(xs, restored):
                    lost += int(x != 0 and y == 0)
                    require((x != 0 and y == 0) == (0 < abs(x) <= s / (2 * fmt.unit)),
                            "scaled underflow threshold")
                yield dict(format=fmt.name, size=size, offset=start, values=list(map(str, xs)),
                           scale=str(s), codes=codes, restored=list(map(str, restored)))
            expected = (8 if fmt is E4 else 4) if size == 18 else 0
            require(lost == expected, "scaling losses")


def products():
    for left in FORMATS:
        for right in FORMATS:
            bits = left.bits + right.bits
            grid = 1 << bits
            pmax = count = widest = largest = 0
            # For fixed i, all 256 shifts enumerate j bijectively.
            for shift in range(256):
                total = 0
                tokens = []
                for i in range(256):
                    j = (i + shift) % 256
                    x, y = i % 128, j % 128
                    neg = (i >= 128) != (j >= 128)
                    if x > left.last or y > right.last:
                        bad = (x > (126 if left is E4 else 124) or
                               y > (126 if right is E4 else 124) or not x or not y)
                        tokens.append("NaN" if bad else ("-inf" if neg else "+inf"))
                        continue
                    a = left.values[x] * right.values[y]
                    p = left.significands[x] * right.significands[y]
                    if a:
                        # The odd part determines the significant bits in binary32.
                        odd = a // (a & -a)
                        require(odd.bit_length() <= 24 and -126 <= a.bit_length() - 1 - bits <= 127,
                                "binary32 product")
                    widest = max(widest, p.bit_length())
                    pmax = max(pmax, p)
                    largest = max(largest, a)
                    count += 1
                    a = -a if neg else a
                    total += a
                    tokens.append(str(Fraction(a, grid)))
                special = {key: tokens.count(key) for key in ("NaN", "+inf", "-inf")}
                q = Fraction(total, grid)
                yield dict(left=left.name, right=right.name, shift=shift,
                           finite=256 - sum(special.values()), nan=special["NaN"],
                           pos_inf=special["+inf"], neg_inf=special["-inf"],
                           products_sha256=hashlib.sha256(",".join(tokens).encode()).hexdigest(),
                           finite_dot=str(q), cast_sat=[f.nearest(q, True) for f in FORMATS],
                           cast_nonsat=[f.nearest(q, False) for f in FORMATS])
            require(count == (254 if left is E4 else 248) * (254 if right is E4 else 248),
                    "finite pair count")
            require(pmax == (15 if left is E4 else 7) * (15 if right is E4 else 7),
                    "maximum significand product")
            require(widest == {18: 8, 25: 7, 32: 6}[bits], "significand bits")
            if left is right is E4:
                require(largest == 52613349376 and largest >= 2**31, "32-bit obstruction")
                require((256 * largest).bit_length() + 1 == 45, "256-term width")
                limit = (2**63 - 1) // largest
                require(limit == 175304787 and limit * largest < 2**63 <= (limit + 1) * largest,
                        "64-bit obstruction")


def verify(path, expected):
    with path.open(encoding="ascii") as f:
        for index, row in enumerate(expected, 1):
            canonical = json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
            require(f.readline() == canonical, f"{path.name} row {index}")
        require(f.read(1) == "", f"{path.name} trailing rows")


def main():
    require(len(sys.argv) < 3, "usage: verify_algebra.py [data-directory]")
    root = Path(sys.argv[1]) if len(sys.argv) == 2 else Path(__file__).with_name("data")
    verify(root / "scaling.jsonl", scaling())
    verify(root / "products.jsonl", products())
    print("algebra PASS  pairs=4x65536 finite=64516+62992+62992+61504 dots=1024 scaling=48")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        sys.exit(f"FAIL {exc}")
