"""Produce exact scalar, batch and optimizer witnesses using closed forms."""

from fractions import Fraction as F


def samples(x):
    values = {"relu": (max(0, x), None if x == 0 else int(x > 0))}
    h = min(1, max(0, (x + 3) / 6))
    hp = None if abs(x) == 3 else h + (x / 6 if abs(x) < 3 else 0)
    values["hard"] = (x * h, hp)
    # Integrate a compactly supported parabolic density.
    c = min(F(1), max(F(-1), x / 2))
    cdf = (2 + 3 * c - c**3) / 4
    values["cubic_gelu"] = (x * cdf, cdf + 3 * x * (1 - c**2) / 8)
    s = 1 / (1 + abs(x))
    q = F(1, 2) + x * s / 2
    values["rational"] = (x * q, q + x * s**2 / 2)
    p = 4 / (4 + abs(x))
    tail = p**2 / 2
    q = tail if x <= 0 else 1 - tail
    values["squared_tail"] = (x * q, q + x * p**3 / 4)
    return values


def scalars(items):
    return [None if x is None else str(x) for x in items]


def batch(k):
    # Positive features make all nonzero slopes contribute with the same sign.
    x = [[F(1 + (i + j * j + k) % 4, 4) for j in range(k)]
         for i in range(4)]
    w = [F(j + 1, 2 * k * (k + 1)) for j in range(k)]
    b, v = F(-1, 2), F(k + 2, k)
    c = [F(i + 1, 4) for i in range(len(x))]
    z = [sum(a * u for a, u in zip(example, w)) + b for example in x]
    results = {}
    for name in samples(z[0]):
        pairs = [samples(t)[name] for t in z]
        y, slopes = zip(*pairs)
        dz = [v * a * r for a, r in zip(c, slopes)]
        dw = [sum(a * r for a, r in zip(column, dz)) for column in zip(*x)]
        dv = sum(a * r for a, r in zip(c, y))
        results[name] = dict(output=scalars(v * t for t in y), dz=scalars(dz),
                             dw=scalars(dw), db=str(sum(dz)), dv=str(dv))
    # Strict lower bounds for the actual analytic gates, independently of the proxies.
    silu = [(1 + t) / (1 + 1 / (1 + t)) for t in z]
    gelu = [F(1, 2) + 2 * t * F(9, 20) for t in z]
    return dict(kind="batch", silu_floor=scalars(silu), gelu_floor=scalars(gelu),
                x=list(map(scalars, x)), w=scalars(w), b=str(b),
                v=str(v), c=scalars(c), z=scalars(z), result=results)


def rows():
    for i in range(-32, 33):
        t = F(i, 4)
        yield dict(kind="point", x=str(t),
                   value_slope={name: scalars(pair) for name, pair in samples(t).items()})
    for size in (1, 2, 3, 4, 7, 13):
        yield batch(size)
    # Coefficients in ascending powers on the negative branch.
    for name, bound, at, gap, wronskian in (
        ("hard", "-3/8", "-3/2", ["9/4", "3", "1"], [18, 12]),
        ("rational", "-1/2", None, ["1"], [2]),
        ("squared_tail", "-1/2", "-4", ["8", "4", "1/2"], [128, 0, -8]),
    ):
        yield dict(kind="bound", name=name, bound=bound, at=at,
                   gap=gap, slope_numerator=wronskian)
    for history in (0, -1):
        m = F(history, 2)
        v = F(2 * history**2, 3)
        # The second gradient is exactly zero.
        mh, vh = m * F(1, 2) / (1 - F(1, 2)**2), v * F(1, 3) / (1 - F(1, 3)**2)
        root = F(abs(history), 2)
        after = F(-1, 2) - 2 * mh / (root + F(1, 6))
        yield dict(kind="adam", history=history, m1=str(m), v1=str(v),
                   corrected=scalars([mh, vh]), root=str(root), after=str(after))
