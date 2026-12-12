"""Build rational and integer certificates. No dependency on any checker."""

import hashlib
import json
import sys
from fractions import Fraction as Q
from pathlib import Path


class Draw:
    """Separate deterministic streams, independent of library PRNG versions."""

    def __init__(self, group, index):
        self.key = f"{group}/{index}/"
        self.counter = 0

    def __call__(self, stop):
        label = f"{self.key}{self.counter}".encode("ascii")
        self.counter += 1
        return int.from_bytes(hashlib.sha256(label).digest()[:8], "big") % stop

    def shuffle(self, xs):
        for i in range(len(xs) - 1, 0, -1):
            j = self(i + 1)
            xs[i], xs[j] = xs[j], xs[i]


def depths(n, draw):
    # Split a leaf into two equal halves. The largest depth is at most n-1.
    leaves = [0]
    while len(leaves) < n:
        i = draw(len(leaves))
        d = leaves.pop(i) + 1
        leaves.extend([d, d])
    draw.shuffle(leaves)
    return leaves


def native(index):
    draw = Draw("native", index)
    a, b = depths(8, draw), depths(8, draw)
    t = [draw(2049) - 1024 for _ in a]
    s = [draw(2049) - 1024 for _ in a]
    if index == 0:
        a = b = [3] * 8
        s = t = [0] * 8
    elif index == 1:
        a = [1, 2, 3, 4, 5, 6, 7, 7]
        b = a[::-1]
        t = [-1024] * 8
        s = [1024] * 8
    elif index == 2:
        t = [-1024] + [1024] * 7
        s = [-x for x in t]
    elif index % 17 == 0:
        s = [x // 2 for x in t]
        t = [x + 300 for x in s]
    if index % 23 == 0:
        b = a
    f = sum((1 << (7 - x)) * (y - x) for x, y in zip(a, b))
    r = sum((1 << (7 - y)) * (x - y) for x, y in zip(a, b))
    diff = [x - y for x, y in zip(s, t)]
    raw = 8 * sum(x * x for x in diff)
    gauge = sum(diff) ** 2
    grad = [8 * x - sum(diff) for x in diff]
    squares = [(8 * x - sum(s)) ** 2 - (8 * y - sum(t)) ** 2
               for x, y in zip(s, t)]
    second = [8 * x - sum(squares) for x in squares]
    return a + b + t + s + [f, r, abs(f - r), raw, raw - gauge, gauge] + grad + second


def pairs(index):
    draw = Draw("pairs", index)
    n = 5 + draw(6)
    if index % 4 == 0:
        a, b = depths(n, draw), depths(n, draw)
        p = [Q(2) ** -x for x in a]
        q = [Q(2) ** -x for x in b]
        k = [y - x for x, y in zip(a, b)]
    else:
        # Prescribe integer exponents. A final coordinate balances the two
        # unnormalized totals before division by their common partition.
        n = 3 + draw(8) if index > 15 else 2
        k = [draw(13) - 6 for _ in range(n - 1)]
        base = [Q(1 + draw(100)) for _ in k]
        delta = sum(x * (Q(2) ** e - 1) for x, e in zip(base, k))
        k.append(-1 - draw(6) if delta > 0 else 1 + draw(6) if delta < 0 else 0)
        base.append(delta / (1 - Q(2) ** k[-1]) if delta else Q(1))
        q = [x / sum(base) for x in base]
        p = [x * Q(2) ** e for x, e in zip(q, k)]
    if index % 19 == 0:
        p, k = q, [0] * n
    f = sum(x * e for x, e in zip(p, k))
    r = -sum(y * e for y, e in zip(q, k))
    return dict(p=p, q=q, k=k, f=f, r=r, d=abs(f - r),
                l1=sum(abs(x - y) for x, y in zip(p, q)),
                chi_pq=sum(x * x / y for x, y in zip(p, q)) - 1,
                chi_qp=sum(y * y / x for x, y in zip(p, q)) - 1)


def ln_unit(x):
    """Return rigorous endpoints for log(x) on [1, 2]."""
    w = (x - 1) / (x + 1)
    # Horner evaluation of 32 terms of 2 atanh(w), with |w| <= 1/3.
    poly = Q(0)
    for j in reversed(range(32)):
        poly = Q(2, 2 * j + 1) + w * w * poly
    left = w * poly
    return left, left + 2 * w**65 / (65 * (1 - w * w))


def nat_cell(p, q):
    log_a, log_b = ln_unit(Q(2))
    left = right = Q(0)
    for x, y in zip(p, q):
        ratio = x / y
        k = 0
        while ratio < 1:
            k -= 1
            ratio *= 2
        while ratio >= 2:
            k += 1
            ratio /= 2
        a, b = ln_unit(ratio)
        left += x * (a + min(k * log_a, k * log_b))
        right += x * (b + max(k * log_a, k * log_b))
    cell = (left * 2**64) // 1
    if right * 2**64 >= cell + 1:
        raise ArithmeticError("undecided KL interval")
    return cell


def general(index):
    draw = Draw("rational", index)
    n = 2 + draw(6)

    def distribution():
        weights = [1 + draw(99) for _ in range(n)]
        return [Q(x, sum(weights)) for x in weights]

    p, q = distribution(), distribution()
    if index == 0:
        q = p
    elif index == 1:
        p, q = [Q(1, 3), Q(2, 3)], [Q(1, 5), Q(4, 5)]
    elif index == 2:
        p = [Q(513, 1024), Q(511, 1024)]
        q = [Q(1, 2)] * 2
    return dict(p=p, q=q, f=nat_cell(p, q), r=nat_cell(q, p))


def quotient(z):
    """Divide the exponential series by the partition, modulo beta^3."""
    exp = [[Q(1), x, x * x / 2] for x in z]
    partition = list(map(sum, zip(*exp)))
    rows = []
    for terms in exp:
        coef = []
        for i, x in enumerate(terms):
            cross = sum(partition[i - j] * c for j, c in enumerate(coef))
            coef.append((x - cross) / partition[0])
        rows.append(coef)
    n, v, w = partition
    return rows, w / n - (v / n) ** 2 / 2  # [beta^2] log Z


def taylor(index):
    draw = Draw("taylor", index)
    n = 2 + draw(9)

    def value():
        return Q(draw(97) - 48, 1 + draw(9))

    t, s = [value() for _ in range(n)], [value() for _ in range(n)]
    a, b = value(), value()
    if index % 11 == 0:
        s = [x + Q(17, 3) for x in t]
    elif index % 13 == 0:
        t = [value()] * n
    elif index % 17 == 0:
        s = t
    if index == 0:
        a, b = Q(2**80), Q(-2**95)
    pt, lt = quotient(t)
    ps, ls = quotient(s)
    g0 = [y[1] - x[1] for x, y in zip(pt, ps)]
    g1 = [y[2] - x[2] for x, y in zip(pt, ps)]
    diff = [x - y for x, y in zip(t, s)]
    loss = ls - lt + sum(row[1] * x for row, x in zip(pt, diff))
    raw = sum(x * x for x in diff)
    center = sum((x - sum(diff) / n) ** 2 for x in diff)
    return dict(t=t, s=s, a=a, b=b, pt=pt, ps=ps, g0=g0, g1=g1, loss=loss,
                raw=raw, center=center, gauge=sum(diff) ** 2 / n)


def moments(u, beta):
    powers = [beta * v for v in u]
    if any(e.denominator != 1 for e in powers):
        raise ArithmeticError("nonintegral geometric exponent")
    weights = [Q(2) ** e.numerator for e in powers]
    partition = sum(weights)
    p = [x / partition for x in weights]
    m = sum(x * v for x, v in zip(p, u))
    var = sum(x * v * v for x, v in zip(p, u)) - m * m
    return p, partition, m, var, -beta * var


def temperature(index):
    draw = Draw("temperature", index)
    n = 2 + draw(9)
    scale = 1 + draw(6)
    u = [scale * (draw(13) - 6) for _ in range(n)]
    if index % 23 == 0:
        u = [u[0]] * n
    low = draw(4) if index % 3 else 0
    lo = Q(low, scale)
    hi = Q(low + 1 + draw(4 - low), scale)
    if index == 1:
        u, lo, hi = [-10, 10, -10], Q(59, 10), Q(6)
    p, zp, mp, vp, dp = moments(u, lo)
    q, zq, mq, vq, dq = moments(u, hi)
    return dict(u=u, lo=lo, hi=hi, p=p, q=q, zp=zp, zq=zq, mp=mp, mq=mq,
                vp=vp, vq=vq, dp=dp, dq=dq)


def write(directory, name, function, count):
    path = directory / (name + ".jsonl")
    with path.open("wb") as out:
        for i in range(count):
            line = json.dumps(function(i), sort_keys=True, separators=(",", ":"), default=str)
            out.write((line + "\n").encode("ascii"))


def main():
    directory = Path(sys.argv[1]) if len(sys.argv) == 2 else Path("data")
    directory.mkdir(exist_ok=True)
    write(directory, "rational", general, 64)
    write(directory, "pairs", pairs, 256)
    write(directory, "taylor", taylor, 256)
    write(directory, "temperature", temperature, 256)
    write(directory, "native", native, 1027)


if __name__ == "__main__":
    main()
