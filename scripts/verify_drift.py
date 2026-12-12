"""Replay each binary32 operation by integer division with round-to-nearest-even."""

from fractions import Fraction
import json
from pathlib import Path


def require(condition, description):
    if not condition:
        raise ValueError(description)


def binary32(x):
    """Return (exact represented value, bits). The fixtures need only normals and +0."""
    if not x:
        return Fraction(0), "00000000"
    magnitude = abs(x)
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    if magnitude < Fraction(2) ** exponent:
        exponent -= 1
    scaled = magnitude * Fraction(2) ** (23 - exponent)
    significand, remainder = divmod(scaled.numerator, scaled.denominator)
    twice = 2 * remainder
    if twice > scaled.denominator or (twice == scaled.denominator and significand % 2):
        significand += 1
    if significand == (1 << 24):
        exponent += 1
        significand >>= 1
    require(-126 <= exponent <= 127, "outside normal binary32 domain")
    bits = ((x < 0) << 31) | ((exponent + 127) << 23) | (significand - (1 << 23))
    result = significand * Fraction(2) ** (exponent - 23)
    return (-result if x < 0 else result), f"{bits:08x}"


def replay(row):
    p, r = row["p"], row["r"]
    require(0 <= r < p and len(row["v"]) == len(row["e"]) == p, "shape")
    require(all(type(e) is int and -8 <= e <= 24 for e in row["e"]), "exponent")
    require(all(type(v) is int and abs(v) <= 1 for v in row["v"]), "value")
    # Scale all masses by 256 so the independent dense oracle is integer-only.
    weights = [1 << (e + 8) for e in row["e"][:r+1]]
    terms = [w * row["v"][j] for j, w in enumerate(weights)]
    oracle = sum(terms), sum(weights)
    require(str(Fraction(*oracle)) == row["exact"], "dense normalization")
    forward = list(range(r, p)) + list(range(r))
    reverse = [r] + forward[:0:-1]
    for label, visit in (("cw", forward), ("ccw", reverse)):
        s = z = Fraction()
        numerator = partition = 0
        for j in visit:
            if j > r:
                continue
            numerator += terms[j]
            partition += weights[j]
            w = Fraction(weights[j], 256)
            product, _ = binary32(w * row["v"][j])
            s, sbits = binary32(s + product)
            z, zbits = binary32(z + w)
        require((numerator, partition) == oracle, "order-dependent integer state")
        _, obits = binary32(s / z)
        require(row[label] == [sbits, zbits, obits], f"{label} binary32 replay")
    changed = [x != y for x, y in zip(row["cw"], row["ccw"])]
    drift = r >= 2
    if row["kind"] == "partition":
        require(changed == [False, drift, drift], "partition witness")
    else:
        require(row["kind"] == "cancellation" and changed == [drift, False, drift],
                "cancellation witness")
    return int(drift)


def mutations(row):
    faults = [dict(row, exact=str(Fraction(row["exact"]) + 1))]
    for label in ("cw", "ccw"):
        for field in range(3):
            bits = row[label].copy()
            bits[field] = f"{int(bits[field], 16) ^ 1:08x}"
            faults.append({**row, label: bits})
    for mutant in faults:
        try:
            replay(mutant)
        except ValueError:
            continue
        raise RuntimeError("undetected drift corruption")
    return len(faults)


def main():
    path = Path(__file__).resolve().parents[1] / "data" / "drift.jsonl"
    rows = [json.loads(line) for line in path.read_text("ascii").splitlines()]
    cases = [(p, kind, r) for p in (3, 4, 8, 16, 64)
             for kind in ("partition", "cancellation") for r in range(p)]
    require([(x["p"], x["kind"], x["r"]) for x in rows] == cases, "drift coverage")
    changed = sum(map(replay, rows))
    killed = sum(map(mutations, rows))
    print(f"binary32 rows={len(rows)} drift={changed} controls={len(rows)-changed} "
          f"exact_residual=0 mutations_rejected={killed}")


if __name__ == "__main__":
    main()
