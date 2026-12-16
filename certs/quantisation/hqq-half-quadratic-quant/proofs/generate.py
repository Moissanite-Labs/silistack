"""Produce canonical witnesses using only integers and rational arithmetic."""

import argparse
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path


def residuals(w, q, s, z):
    return [a - s * (b - z) for a, b in zip(w, q, strict=True)]


def centres(w, q, s):
    a = sorted(b - Q(v, s) for v, b in zip(w, q, strict=True))
    n = len(a)
    return {"mean": Q(sum(a), n), "median": [a[(n - 1) // 2], a[n // 2]]}


def location(w, q, s):
    return dict(weights=w, codes=q, scale=s, **centres(w, q, s))


def costs(r):
    magnitudes = sorted(map(abs, r))
    return {
        "inlier_absolute": sum(map(abs, r[1:])),
        "trimmed_absolute": sum(magnitudes[:-1]),
        "huber": sum(Q(x*x, 2) if x <= 1 else x - Q(1, 2) for x in magnitudes),
    }


def separation(n, m):
    s = Q(3, 2)
    q = [1] + [i % 4 for i in range(1, n)]
    w = [m] + [s * (k - 1) for k in q[1:]]
    fit = centres(w, q, s)
    return dict(size=n, outlier=m, **fit,
                l1=costs(residuals(w, q, s, fit["median"][0])),
                l2=costs(residuals(w, q, s, fit["mean"])))


def joint():
    q = [0, 0, 1, 1, 1, 2]
    w = [Q(-2, 9)] * 2 + [Q(4, 9)] * 3 + [Q(10, 9) + 64]
    s = w[2] - w[0]
    z = -w[0] / s
    xbar, ybar = Q(sum(q), len(q)), Q(sum(w), len(w))
    cov = sum((x - xbar) * (y - ybar) for x, y in zip(q, w, strict=True))
    slope = cov / sum((x - xbar)**2 for x in q)
    zero = xbar - ybar / slope
    return dict(codes=q, weights=w, scale=s, zero=z,
                absolute=sum(map(abs, residuals(w, q, s, z))),
                two_thirds=16, ls_scale=slope, ls_zero=zero,
                squared=sum(x*x for x in residuals(w, q, slope, zero)))


def optima():
    # The last pair moves two entries, from opposite sides to the same side.
    q = [0, 1, 2, 3, 4]
    s = Q(5, 7)
    anchored = [s * (k - Q(4, 3)) for k in q[:3]]
    return {
        "locations": [
            location([7], [2], Q(3, 2)),
            location([0, 1, 2], [0]*3, 1),
            location([10, 1, 2], [0]*3, 1),
            location([Q(-4, 7), 1, 0, Q(1, 3)], [0, 3, 2, 0], Q(2, 3)),
            location(anchored + [-17, 19], q, s),
            location(anchored + [10**24, 10**48], q, s),
        ],
        "separation": [separation(n, k*n) for n in (3, 4, 7, 64)
                       for k in (2, Q(37, 3), 2**80)],
        "joint": joint(),
    }


def shrink(x, threshold):
    return max(0, x - threshold) + min(0, x + threshold)


def trajectory(w, q, s, beta, z, e, count):
    def loss(point, aux):
        r = residuals(w, q, s, point)
        return sum(abs(a) + Q(beta, 2) * (x - a)**2
                   for x, a in zip(r, aux, strict=True))

    steps = []
    record = dict(weights=w, codes=q, scale=s, beta=beta,
                  zero=z, auxiliary=e, initial=loss(z, e), steps=steps)
    for _ in range(count):
        r = residuals(w, q, s, z)
        updated = [shrink(x, Q(1, beta)) for x in r]
        corrected = [v - a for v, a in zip(w, updated, strict=True)]
        new_z = centres(corrected, q, s)["mean"]
        margin = Q(len(w)*beta, 2) * s*s * (new_z - z)**2
        steps.append(dict(auxiliary=updated, zero=new_z, margin=margin,
                          after_shrink=loss(z, updated), loss=loss(new_z, updated)))
        z, e = new_z, updated
    return record


def splitting():
    return {
        "mixed": trajectory([Q(-7, 3), Q(1, 2), Q(17, 5), 9, 0],
                            [0, 1, 3, 2, 0], Q(4, 3), Q(3, 2), Q(1, 2),
                            [1, -2, 0, Q(1, 5), 0], 8),
        "ties": trajectory([-2, -1, 0, 1, 2], [0]*5, 1, 1, 0, [0]*5, 2),
        "stationary": trajectory([12, 0, 0], [0]*3, 1, 1, Q(-1, 2),
                                 [Q(21, 2), 0, 0], 1),
        "small": [trajectory([12, 0, 0], [0]*3, 1, b, 0, [0]*3, 2)
                  for b in (Q(1, 12), Q(1, 24), Q(1, 10**30))],
        "large": [trajectory([12, 0, 0], [0]*3, 1, b, 2, [0]*3, 1)
                  for b in (2, 2**20, 2**100)],
    }


def half(x):
    """Encode non-negative values up to 65504, with ties to even."""
    if not 0 <= x <= 65504:
        raise ValueError("outside finite witness range")
    step = Q(1, 2**24)
    exponent = 1
    while x >= 2048 * step:
        exponent += 1
        step *= 2
    return (exponent - 1) * 1024 + round(x / step)


def decode(bits):
    exp, frac = divmod(bits, 1024)
    if exp == 0:
        return Q(frac, 2**24)
    return (1024 + frac) * Q(2)**(exp - 25)


def storage():
    s, z = Q(2, 3), Q(1, 3)
    q = [0, 1]
    w = [s * (k - z) for k in q]
    stored_s, stored_z = half(s), half(z)
    r = residuals(w, q, decode(stored_s), decode(stored_z))
    return {
        "rounding": dict(scale=s, zero=z, scale_bits=stored_s, zero_bits=stored_z,
                         codes=q, weights=w, residuals=r, absolute=sum(map(abs, r))),
        "boundary": [[x, half(x)] for x in
                     (0, Q(1, 2**25), Q(3, 2**25), Q(1, 2**14),
                      Q(2049, 2048), Q(2051, 2048), 65504)],
        "metadata": [
            dict(bits=b, size=g, plain=b + Q(32, g),
                 double=b + Q(16, g) + Q(64, 256*g))
            for b in (2, 4) for g in (32, 64, 128)
        ],
    }


def canonical(value):
    if isinstance(value, Q):
        return int(value) if value.denominator == 1 else str(value)
    if isinstance(value, list):
        return [canonical(item) for item in value]
    if isinstance(value, dict):
        return {k: canonical(v) for k, v in value.items()}
    if type(value) is not int:
        raise TypeError("only exact numbers are allowed")
    return value


def artefacts():
    sums = []
    for name, data in [("optima", optima()), ("splitting", splitting()), ("storage", storage())]:
        path = f"certificates/{name}.json"
        payload = (json.dumps(canonical(data), sort_keys=True, indent=2) + "\n").encode("ascii")
        sums.append(f"{sha256(payload).hexdigest()}  {path}\n")
        yield path, payload
    yield "SHA256SUMS", "".join(sums).encode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path, help="write to a directory instead of comparing")
    args = parser.parse_args()
    for path, payload in artefacts():
        if args.write is None:
            if (Path(__file__).resolve().parents[1] / path).read_bytes() != payload:
                raise SystemExit(f"regeneration mismatch in {path}")
        else:
            target = args.write / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
    print("Generated three exact certificates and SHA256SUMS" if args.write else
          "Byte-exact regeneration of three certificates and SHA256SUMS passed")


if __name__ == "__main__":
    main()
