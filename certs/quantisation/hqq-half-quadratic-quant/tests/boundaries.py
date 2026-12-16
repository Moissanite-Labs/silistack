"""Exercise the median rank bounds and every non-negative finite half word."""

from fractions import Fraction as Q
from itertools import combinations_with_replacement as samples
from pathlib import Path
import runpy


ROOT = Path(__file__).resolve().parents[1]
generate = runpy.run_path(str(ROOT / "proofs/generate.py"))
verify = runpy.run_path(str(ROOT / "proofs/verify.py"))


def check_ranks():
    count = 0
    for n in range(1, 10):
        for k in range((n - 1) // 2 + 1):
            for fixed in samples((-1, 0, 1), n - k):
                for moving in samples((-100, -1, 0, 1, 100), k):
                    weights = [-a for a in fixed + moving]
                    ends = generate["centres"](weights, [0]*n, 1)["median"]
                    below = sum(a < fixed[0] for a in moving)
                    above = sum(a > fixed[-1] for a in moving)
                    for j, value in zip(((n - 1) // 2, n // 2), ends, strict=True):
                        if not fixed[j-k] <= value <= fixed[j]:
                            raise ValueError("median outside rank bounds")
                        if below + above == k and value != fixed[j-below]:
                            raise ValueError("median moved beyond saturation")
                    count += 1
    print(f"Median rank and saturation checks passed on {count} groups")


def check_half():
    # Move in integer units of the smallest subnormal. At each new normal
    # binade, double the spacing only after reaching its first value.
    position = 0
    for word in range(0x7C00):
        x = Q(position, 1 << 24)
        if generate["decode"](word) != x or generate["half"](x) != word:
            raise ValueError(f"binary16 round trip failed at {word}")
        verify["nearest"](x, word)
        if word < 0x7BFF:
            stride = 1 << max(0, word // 1024 - 1)
            middle = Q(2*position + stride, 1 << 25)
            even = word + word % 2
            if generate["half"](middle) != even:
                raise ValueError(f"binary16 tie failed above {word}")
            verify["nearest"](middle, even)
            position += stride
    print("Binary16 checks passed on 31744 values and 31743 midpoint ties")


if __name__ == "__main__":
    check_ranks()
    check_half()
