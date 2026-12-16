"""Construct a deterministic catalogue of small, fully synthetic certificates."""

import json
import sys
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import drift
import exact
import packing

DATA = Path(__file__).resolve().parents[1] / "data" / "certificates.jsonl"


def line(record):
    """Rationals use reduced strings. Integral structural fields stay numbers."""
    return json.dumps(record, default=_rational, sort_keys=True, separators=(",", ":"))


def _rational(value):
    if isinstance(value, F):
        return str(value)
    raise TypeError("not a certificate value")


def fixture(case, m):
    if case == "pair":
        return exact.greedy_fixture()
    if case == "outlier":
        return exact.outlier_fixture()
    if case != "band" or m not in (4, 8):
        raise ValueError("unknown calibration")
    # Invertible upper bidiagonal, rational and signed, with no data dependency.
    x = tuple(tuple(F(1) if i == j else F((-1)**i, 2) if i + 1 == j else F(0)
                    for j in range(m)) for i in range(m))
    return x, tuple(F((-1)**j * (2 * j + 1), 3) for j in range(m))


def groups():
    for n, m in packing.FORMATS:
        for keep in combinations(range(m), n):
            yield n, m, keep


def problems():
    for _, m, keep in groups():
        yield "band", m, tuple(j for j in range(m) if j not in keep)
    for j in range(4):
        yield "band", 4, (j,)
    for case in ("pair", "outlier"):
        for pruned in combinations(range(4), 2):
            yield case, 4, pruned


def illegal():
    for i in range(4):
        for j in range(i + 1):
            yield i, j
    yield -1, 2
    yield 1, 4


def masks():
    for n, m, keep in groups():
        row = tuple(F(2 * j - 3, 5) if j in keep else F(0) for j in range(m))
        payload = packing.pack(row, [keep], n, m)
        yield dict(kind="mask", n=n, m=m, keep=keep, row=row, values=payload.values,
                   code=int.from_bytes(payload.metadata, "little"))
    for indices in illegal():
        try:
            packing.encode(indices, 2, 4)
        except ValueError:
            yield dict(kind="illegal", indices=indices)
        else:
            raise ArithmeticError("accepted an illegal pair")


def solutions():
    for case, m, pruned in problems():
        x, w = fixture(case, m)
        h = exact.gram(x)
        result = exact.obs(h, w, pruned)
        _, pivots = exact.ldl(h)
        record = dict(kind="obs", case=case, x=x, w=w, pruned=pruned, pivots=pivots,
                      delta=result.delta, loss=result.loss, naive=result.naive, gap=result.gap)
        if len(pruned) == 1:
            record["column"] = tuple(row[pruned[0]] for row in exact.inverse(h))
        yield record


def policies():
    for case in ("outlier", "pair"):
        x, w = fixture(case, 4)
        h = exact.gram(x)
        magnitude = exact.magnitude_scores(w)
        wanda = exact.wanda_scores(h, w)
        yield dict(kind="policy", case=case, single=exact.single_scores(h, w),
                   magnitude=magnitude, wanda=wanda,
                   by_magnitude=exact.select(magnitude, 2), by_wanda=exact.select(wanda, 2),
                   static=exact.greedy(h, w, 2, recompute=False).pruned,
                   sequential=exact.greedy(h, w, 2).pruned,
                   joint=exact.joint(h, w, 2).pruned)


def records():
    yield from masks()
    yield from solutions()
    yield from policies()
    x, v, lam = exact.singular_fixture()
    fixed = exact.ridge(exact.gram(x), lam)
    yield dict(kind="ridge", x=x, v=v, ridge=lam, pivots=exact.ldl(fixed)[1])
    for precision in (8, 24):
        yield dict(kind="drift", **drift.witness(precision))


if __name__ == "__main__":
    content = "".join(line(record) + "\n" for record in records())
    DATA.write_bytes(content.encode("ascii"))
    print(f"wrote {content.count(chr(10))} records")
