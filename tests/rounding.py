"""Exact binary32 rounding on small normal values, including each intermediate."""

from fractions import Fraction as F
from struct import pack, unpack


def check(ok, label):
    if not ok:
        raise ValueError(label)


def f32(x):
    """Round with integer ties-to-even and check an independent machine conversion."""
    x = F(x)
    if not x:
        return F(0)
    e = x.numerator.bit_length() - x.denominator.bit_length()
    if abs(x) < F(2)**e:
        e -= 1
    check(-126 <= e < 127, "outside rounding domain")
    ulp = F(2)**(e - 23)
    result = round(x / ulp) * ulp
    observed, = unpack(">f", pack(">f", float(x)))
    check(result == F(observed), "binary32 conversion mismatch")
    return result


def total(values):
    s = F(0)
    for x in values:
        s = f32(s + x)
    return s


def normalized(weights):
    values = list(map(f32, weights))
    z = total(values)
    return [f32(x / z) for x in values]


def pair(tenths):
    q = [F(n, 10) for n in tenths]
    p = q.copy()
    gap = F(1, 10**8)
    p[0] += gap
    p[-1] -= gap
    check(sum(p) == sum(q) == 1 and min(p + q) > 0, "exact simplex")
    residual = [max(0, a - b) for a, b in zip(p, q)]
    check(sum(residual) == gap and residual[0] / gap == 1, "exact correction")
    return p, q


def main():
    p, q = pair([5, 5])
    residual = [max(0, f32(f32(a) - f32(b))) for a, b in zip(p, q)]
    check(residual[0] == total(residual) == 0, "expected zero numerator and divisor")

    p, q = pair([7, 2, 1])
    # Scale both exact simplexes by three before the two independent normalizations.
    a, b = [normalized([3 * x for x in dist]) for dist in (p, q)]
    diff = f32(a[0] - b[0])
    check(f32(p[0]) >= f32(q[0]) and diff == -F(1, 2**24), "reversed difference")

    p, q = pair([1, 6, 1, 1, 1])
    overlap = total(min(f32(x), f32(y)) for x, y in zip(p, q))
    reject = f32(1 - overlap)
    check(reject == -F(1, 2**23), "negative rejection mass")
    print(f"binary32 gap=1/100000000 divisor=0 normalized_difference={diff} rejection={reject}")


if __name__ == "__main__":
    main()
