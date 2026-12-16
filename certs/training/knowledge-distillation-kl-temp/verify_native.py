"""Check the native wire format against exact probability and derivative formulas."""

import json
from fractions import Fraction as F
from pathlib import Path

K = 8
DEN = 128


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def law(depths):
    require(all(1 <= e <= 7 for e in depths), "depth out of range")
    p = [F(1, 2**e) for e in depths]
    require(sum(p) == 1, "incomplete prefix lengths")
    return p


def divergence(p, q):
    total = F(0)
    for x, y in zip(p, q):
        ratio = x / y
        exponent = ratio.numerator.bit_length() - ratio.denominator.bit_length()
        require(F(2)**exponent == ratio, "power of two required")
        total += x * exponent
    require(total >= 0 and (total == 0) == (p == q), "Gibbs failure")
    return total


def derivatives(z):
    # At beta = 0, Z = K, Z' = sum z and Z'' = sum z^2.
    # Differentiate Z p_i = exp(beta z_i) twice before scaling.
    require(max(map(abs, z)) <= 1024, "logit out of range")
    d1, d2 = sum(z), sum(x**2 for x in z)
    first = [(x - F(d1, K)) / K for x in z]
    second = [(x**2 - F(d2, K) - 2 * d1 * u) / K for x, u in zip(z, first)]
    require(sum(first) == sum(second) == 0, "derivative mass")
    return first, second


def check(row):
    require(type(row) is list and len(row) == 54, "bad width")
    require(all(type(x) is int for x in row), "expected integers")
    p, q = law(row[:K]), law(row[K:2*K])
    t, s = row[2*K:3*K], row[3*K:4*K]
    f, r = divergence(p, q), divergence(q, p)
    u, v = derivatives(t)
    w, x = derivatives(s)
    g0 = [b - a for a, b in zip(u, w)]
    g1 = [(b - a) / 2 for a, b in zip(v, x)]
    raw = K * sum((a - b)**2 for a, b in zip(t, s))
    center = K**3 * sum(c**2 for c in g0)
    gauge = K**2 * (F(sum(t), K) - F(sum(s), K))**2
    require(center + gauge == raw, "gauge decomposition")
    expected = [DEN*f, DEN*r, DEN*abs(f-r), raw, center, gauge]
    expected.extend(K**2 * c for c in g0)
    expected.extend(2 * K**4 * c for c in g1)
    require(row[4*K:] == expected, "wrong native output")
    return f != r, raw == gauge > 0, any(g1)


def main():
    path = Path(__file__).resolve().parent / "data" / "native.jsonl"
    i = rejected = 0
    rows = set()
    asymmetric = shifted = curved = 0
    with path.open("rb") as stream:
        for i, line in enumerate(stream, 1):
            row = json.loads(line)
            require(line == (json.dumps(row, separators=(",", ":")) + "\n").encode(),
                    f"noncanonical native row {i}")
            try:
                a, b, c = check(row)
            except ValueError as err:
                raise ValueError(f"native row {i}: {err}") from err
            asymmetric += a
            shifted += b
            curved += c
            rows.add(line)
            # Cycle through all 54 fields and test every slot in the last row.
            for slot in (range(len(row)) if i == 1027 else [(i - 1) % len(row)]):
                bad = row.copy()
                bad[slot] ^= 1
                try:
                    check(bad)
                except ValueError:
                    rejected += 1
                else:
                    raise ValueError(f"surviving mutation in row {i}, slot {slot}")
    require(i == len(rows) == 1027 and min(asymmetric, shifted, curved) > 0,
            "native coverage")
    print(f"native rows={i} asymmetric={asymmetric} pure_shifts={shifted} "
          f"mutations_rejected={rejected} PASS")


if __name__ == "__main__":
    main()
