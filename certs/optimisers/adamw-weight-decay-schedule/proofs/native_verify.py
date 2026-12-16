"""Check the fixed-scale C fixture directly against the fractional equations."""

from fractions import Fraction as F
import json
from pathlib import Path
import sys


def require(value, reason):
    if not value:
        raise ValueError(reason)


def check(lines):
    rows = [json.loads(line) for line in lines]
    require(len(rows) == 37, "wrong batch size")
    for line, row in zip(lines, rows):
        require(isinstance(row, list) and len(row) == 16 and all(type(x) is int for x in row),
                "invalid integer batch")
        require(line == (json.dumps(row, separators=(",", ":"))+"\n").encode(), "encoding")
    squared = sum(row[0]**2 for row in rows)
    require(squared == 4000000**2, "Pythagorean construction")
    trigger, guard, tie, maxima = set(), set(), set(), set()
    for g, m, v, h, w, p, u, d, first, second, high, weight, norm, tau, clip, stuck in rows:
        require(max(map(abs, [g, m, w, p])) <= 10**6 and 0 <= v <= h <= 10**12, "input")
        require(abs(d) <= 16 and 0 <= tau <= 10**7 and 0 <= u < 65536, "range")
        require(0 < (u & 32767) < 0x7f80, "finite nonzero BF16 required")
        require(F(first, 4) == m+F(1, 4)*(g-m), "first EMA")
        updated = v+F(1, 8)*(g**2-v)
        require(F(second, 8) == updated and F(high, 8) == max(h, updated), "second EMA/max")
        require(F(weight, 32) == w-F(1, 8)*(p+F(1, 4)*w), "decoupled decay")
        require(norm == squared and clip == (squared > tau**2), "clip")
        # The inward gap halves at exact powers above the first normal binade.
        narrow = (u & 32767) >= 256 and u % 128 == 0 and (d > 0) == (u < 32768)
        half_gap = 1 if narrow else 2
        require(stuck == (abs(d) < half_gap or (abs(d) == half_gap and u % 2 == 0)),
                "directional rounding")
        trigger.add((norm > tau*tau) - (norm < tau*tau))
        maxima.add(updated > h)
        guard.add(stuck)
        if abs(d) == half_gap:
            tie.add((half_gap, u % 2))
    require(trigger == {-1, 0, 1} and guard == maxima == {0, 1}, "branch coverage")
    require(tie == {(1, 0), (2, 0), (2, 1)}, "incomplete ties")


def main(path):
    lines = path.read_bytes().splitlines(keepends=True)
    check(lines)
    killed = 0
    for index, line in enumerate(lines):
        for col in (8, 9, 10, 11, 12, 14, 15):
            damaged = list(lines)
            row = json.loads(line)
            row[col] ^= 1
            damaged[index] = (json.dumps(row, separators=(",", ":"))+"\n").encode()
            try:
                check(damaged)
            except ValueError:
                killed += 1
            else:
                raise ValueError("native data mutation survived")
    print(f"native fixture rows={len(lines)} mutations={killed}")


if __name__ == "__main__":
    if len(sys.argv) > 2:
        sys.exit("usage: native_verify.py [file]")
    default = Path(__file__).resolve().parents[1] / "data" / "native.jsonl"
    main(Path(sys.argv[1]) if len(sys.argv) == 2 else default)
