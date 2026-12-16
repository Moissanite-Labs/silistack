"""Emit exact support, temperature and binary32 witness specifications."""

import json
import sys
from fractions import Fraction as F
from pathlib import Path


def geometric(exponents):
    weights = [F(2) ** x for x in exponents]
    return [w / sum(weights) for w in weights]


def support():
    p = [F(1, 2), F(1, 2), F(0)]
    yield dict(kind="support", n=0, p=p, q=[F(1), F(0), F(0)],
               forward="infinite", reverse=F(1))
    for n in (2, 3, 4, 8, 16, 32, 64, 128, 256, 512, 1024):
        e = F(1, 2**n)
        # 0 < -log2(1 - e) < 2e / (1 - e).
        base = F(n, 2) - 1
        yield dict(kind="support", n=n, p=p, q=[1 - e, e, F(0)],
                   forward=[base, base + e / (1 - e)],
                   reverse=[1 - (n + 2) * e, 1 - n * e])


def modes():
    p = [F(1, 2), F(0), F(1, 2)]

    def entry(kind, index, q, maximum):
        product = q[0] * q[2]
        return dict(kind=kind, index=index, p=p, q=q, gap=maximum - product,
                    reverse="infinite" if q[1] else F(1),
                    recall=(int(q[0] > 0) + int(q[2] > 0)) * F(1, 2))

    for i in range(-16, 17):
        x = 1 - F(abs(i), 16)
        q = [(3 - 2*x) / 3, x * (2 - x) / 3, x*x / 3]
        yield entry("curve", i, q[::-1] if i > 0 else q, F(1, 9))
    for i in range(9):
        b = F(i, 24)
        yield entry("linear", i, [1 - 2*b, b, b], F(1, 8))


def collapse():
    for k in (3, 4, 5, 6, 7, 8, 12, 16):
        left = list(range(k - 1, -1, -1))
        right = [k - 1, *range(k - 1)]
        q = [F(1, 2**min(i, k - 1)) for i in range(1, k + 1)]
        gradients = [[y - x for y, x in zip(q, geometric(t))] for t in (left, right)]
        yield dict(kind="collapse", k=k, left=left, right=right, q=q,
                   hard_bits=F(1), hard_gradient=[q[0] - 1, *q[1:]],
                   gradients=gradients,
                   energy=sum((x - y)**2 for x, y in zip(*gradients)))


def mismatch():
    for a, b in ((1, 2), (2, 1), (2, 3), (3, 2), (1, 4), (4, 1)):
        for shape in ((0, 1, -2), (2, 3, -1, 3)):
            t = [a*b*x + 1 for x in shape]
            # A common offset of one cancels in both normalizations.
            p = geometric([b*x for x in shape])
            q = geometric([a*x for x in shape])
            yield dict(kind="mismatch", teacher_T=a, student_T=b, t=t, p=p, q=q,
                       gradient=[(y - x) / b for y, x in zip(q, p)],
                       optimum=[F(b, a)*x for x in t])


def binary32():
    for m in (160, 192, 256):
        yield dict(kind="overflow", z=[m, m - 1], T=F(1),
                   exact=geometric([m, m - 1]),
                   naive=["nan", "nan"], shifted=["positive", "positive"])
        yield dict(kind="underflow", z=[0, -m // 16], T=F(1, 16),
                   exact=geometric([0, -m]),
                   naive=["positive", "zero"], shifted=["positive", "zero"],
                   forward="infinite")


def main():
    out = Path(sys.argv[1]) if len(sys.argv) == 2 else Path("data")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "witnesses.jsonl").open("w", encoding="ascii", newline="\n") as stream:
        for group in (support, modes, collapse, mismatch, binary32):
            for witness in group():
                stream.write(json.dumps(witness, default=str, sort_keys=True,
                                        separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
