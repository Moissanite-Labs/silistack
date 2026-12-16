"""Enclose every rate of one 8192-dimensional head between verified native lanes."""

from collections import Counter
from fractions import Fraction as F
import json
from math import ceil, floor
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def roots():
    # (32768 theta_i)^1024 = 2^(15360 - 3i) for b=4096, d=8192.
    # Scan downwards once over the grid. Test both endpoints independently.
    x = 32768
    power = x**1024
    for i in range(4096):
        target = 1 << (15360 - 3*i)
        while power > target:
            x -= 1
            power = x**1024
        upper = x + (power != target)
        require(1 <= x <= upper <= 32768 and power <= target <= upper**1024, "root bracket")
        yield x, upper, target


def grid(executable, taus):
    rows = subprocess.check_output([executable, "--grid"]).splitlines()
    require(len(rows) == 32768, "grid size")
    values = {}
    for i, row in enumerate(rows, 1):
        x, band, num, den, c, d = map(int, row.split())
        require(x == i and band == (x > 50) + (x > 1608), "grid ordering or band")
        # At s=beta=32 the ramp simplifies to theta * cycles / 32.
        # Test the linear form, including the unscaled and divided bands.
        expected = ((248*x, 0), (0, 31*x*x), (32*248*x, 0))[band]
        require((c, d) == expected, "symbolic rate")
        divisor = 32768*248*32
        require(num == 710*c + 113*d and den == 710*divisor, "fixed projection")
        rates = tuple((c + d/tau)/divisor for tau in reversed(taus))
        require(0 < rates[0] <= rates[1] and (x == 1 or values[x-1][1] < rates[0]),
                "grid monotonicity")
        values[x] = rates
    return values


def main(executable):
    data = json.loads((ROOT / "data/geometry.json").read_bytes())
    taus = tuple(2*F(p) for p in data["pi"])
    values = grid(executable, taus)
    # Compare to both irrational cut-offs by raising positive bounds to 1024.
    # For integral targets a strict lower comparison uses the ceiling,
    # and a strict upper comparison uses the floor.
    cuts = [(ceil((k*taus[0])**1024), floor((k*taus[1])**1024)) for k in (8, 256)]
    counts = Counter()
    for left, right, target in roots():
        lo, hi = values[left][0], values[right][1]
        require(0 < lo <= hi <= 1, "rate enclosure")
        band = 0
        for lower, upper in cuts:
            require(target < lower or target > upper, "ambiguous threshold")
            band += target > upper
        counts[band] += 1
        if band == 0:
            require(lo == F(left, 32768*32), "low endpoint")
        if band == 2:
            require(hi == F(right, 32768), "high endpoint")
    require(sum(counts.values()) == 4096 and len(counts) == 3, "head coverage")
    print(f"native head OK d=8192 pairs=4096 high={counts[2]} ramp={counts[1]} low={counts[0]}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "build/verify")
