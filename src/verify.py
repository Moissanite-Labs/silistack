"""Verify the ordered JSONL catalogue by exact identities, without fitting weights."""

import argparse
import json
import sys
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, zip_longest
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import corpus
import drift
import packing

LIMIT = 8192


def catalogue():
    for n, m, keep in corpus.groups():
        yield "mask", n, m, keep
    for pair in corpus.illegal():
        yield "illegal", pair
    for case, m, pruned in corpus.problems():
        yield "obs", case, m, pruned
    yield "policy", "outlier"
    yield "policy", "pair"
    yield "ridge",
    for precision in (8, 24):
        yield "drift", precision


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rational(token):
    # Bound both the syntax and the work before constructing a Fraction.
    require(type(token) is str and 0 < len(token) <= 64, "expected a rational string")
    parts = token.split("/")
    require(len(parts) <= 2 and parts[0].removeprefix("-").isdigit()
            and parts[-1].removeprefix("-").isdigit(), "bad rational")
    value = F(token)
    require(str(value) == token, "unreduced rational")
    return value


def vector(obj, key, size):
    data = obj[key]
    require(type(data) is list and len(data) == size, "wrong vector size")
    return tuple(map(rational, data))


def apply(rows, v):
    return tuple(sum(F(a) * b for a, b in zip(row, v, strict=True)) for row in rows)


def energy(x, delta):
    return sum(r * r for r in apply(x, delta)) / 2


def gram(columns, ridge=0):
    return tuple(tuple(v + (ridge if i == j else 0)
                       for j, v in enumerate(apply(columns, col)))
                 for i, col in enumerate(columns))


def pivots(h):
    """Upper triangular elimination. Each pivot is a leading-minor ratio."""
    a = [list(row) for row in h]
    for k, row in enumerate(a):
        require(row[k] > 0, "nonpositive leading minor")
        for lower in a[k + 1:]:
            multiplier = lower[k] / row[k]
            for j in range(k, len(row)):
                lower[j] -= multiplier * row[j]
    return tuple(row[i] for i, row in enumerate(a))


def obs(obj, case, m, pruned):
    x, w = corpus.fixture(case, m)
    columns = tuple(zip(*x))
    d = vector(obj, "delta", m)
    gradient = apply(columns, apply(x, d))
    naive = tuple(-w[i] if i in pruned else 0 for i in range(m))
    for i in range(m):
        if i in pruned:
            require(d[i] == -w[i], "infeasible removal")
        else:
            require(gradient[i] == 0, "nonstationary survivor")
    best, base = energy(x, d), energy(x, naive)
    difference = tuple(a - b for a, b in zip(naive, d))
    require(base - best == energy(x, difference), "incorrect quadratic gap")
    require((base > best) == any(difference), "strictness mismatch")
    result = dict(kind="obs", case=case, x=x, w=w, pruned=pruned, delta=d,
                  loss=best, naive=base, gap=base - best, pivots=pivots(gram(columns)))
    if len(pruned) == 1:
        q, = pruned
        z = vector(obj, "column", m)
        e = tuple(int(i == q) for i in range(m))
        require(apply(columns, apply(x, z)) == e, "invalid inverse column")
        require(d == tuple(-w[q] * v / z[q] for v in z), "singleton update")
        require(best == w[q] ** 2 / (2 * z[q]), "singleton loss")
        result["column"] = z
    return result


def policy(case):
    x, w = corpus.fixture(case, 4)
    y = apply(x, w)
    columns = tuple(zip(*x))

    def cost(pruned):
        # The final Schur pivot is the squared distance from y to span(X_free).
        basis = tuple(c for i, c in enumerate(columns) if i not in pruned)
        return pivots(gram(basis + (y,)))[-1] / 2

    def lowest(scores):
        return tuple(sorted(sorted(range(4), key=scores.__getitem__)[:2]))

    mag = tuple(F(v)**2 for v in w)
    wanda = tuple(s * sum(a * a for a in c) for s, c in zip(mag, columns))
    single = tuple(cost((i,)) for i in range(4))
    losses = {s: cost(s) for s in combinations(range(4), 2)}
    joint = min(losses, key=losses.get)
    first = single.index(min(single))
    sequential = min((s for s in losses if first in s), key=losses.get)
    if case == "pair":
        require(losses[lowest(single)] > losses[joint] and losses[sequential] > losses[joint],
                "missing greedy obstruction")
    else:
        require(0 in lowest(mag) and 0 not in lowest(wanda) and lowest(wanda) == joint
                and losses[lowest(mag)] > losses[joint], "missing outlier obstruction")
    return dict(kind="policy", case=case, magnitude=mag, wanda=wanda, single=single,
                by_magnitude=lowest(mag), by_wanda=lowest(wanda), static=lowest(single),
                sequential=sequential, joint=joint)


def expected(obj, kind, *args):
    if kind == "obs":
        return obs(obj, *args)
    if kind == "policy":
        return policy(*args)
    if kind == "mask":
        n, m, keep = args
        code = sum(j * m**i for i, j in enumerate(keep))
        require(packing.decode(code, n, m) == keep, "metadata inverse")
        row = tuple(F(2 * j - 3, 5) if j in keep else F(0) for j in range(m))
        return dict(kind=kind, n=n, m=m, keep=keep, row=row,
                    values=tuple(row[j] for j in keep), code=code)
    if kind == "illegal":
        pair, = args
        require(not 0 <= pair[0] < pair[1] < 4, "valid pair")
        return dict(kind=kind, indices=pair)
    if kind == "ridge":
        x = ((1, 0, 1), (0, 1, 1))
        v, lam = (1, 1, -1), F(1, 2)
        columns = tuple(zip(*x))
        require(any(v) and not any(apply(gram(columns), v)), "invalid null vector")
        return dict(kind=kind, x=x, v=v, ridge=lam, pivots=pivots(gram(columns, lam)))
    if kind == "drift":
        rec = drift.witness(*args)
        x, w, d = rec["x"], rec["w"], rec["rounded_delta"]
        cols = tuple(zip(*x))
        pivots(gram(cols))
        pivots(rec["rounded_h"])
        kkt = apply(cols, apply(x, d))[:2]
        optimum = pivots(gram(cols[:2] + (apply(x, w),)))[-1] / 2
        require(d[2] == -w[2] and any(kkt) and kkt == rec["kkt"], "invalid residual")
        require(energy(x, d) == rec["loss"] > rec["naive_loss"] == energy(x, (0, 0, -w[2]))
                > optimum == rec["optimal_loss"], "invalid drift loss")
        return dict(kind=kind, **rec)
    raise ValueError("unknown kind")


def check(raw, key):
    """Accept one canonical ASCII record in its designated catalogue slot."""
    require(type(raw) is bytes and len(raw) <= LIMIT and raw.isascii(), "bad encoding or size")
    try:
        obj = json.loads(raw.decode("ascii"))
        require(type(obj) is dict and obj.get("kind") == key[0], "wrong record kind")
        # Comparing the complete encoding rejects extra fields, duplicates, type
        # confusion (including true vs 1), noncanonical numbers and whitespace.
        wanted = corpus.line(expected(obj, *key)).encode("ascii") + b"\n"
        require(wanted == raw, "record differs from canonical certificate")
    except (KeyError, ArithmeticError, TypeError, RecursionError) as exc:
        raise ValueError("invalid record") from exc
    return obj


def verify(path):
    counts = Counter()
    with Path(path).open("rb") as stream:
        lines = iter(lambda: stream.readline(LIMIT + 1), b"")
        for number, (key, raw) in enumerate(zip_longest(catalogue(), lines), 1):
            require(key and raw, "incomplete or extended catalogue")
            try:
                check(raw, key)
            except ValueError as exc:
                raise ValueError(f"record {number} failed ({exc})") from exc
            counts[key[0]] += 1
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=corpus.DATA)
    try:
        counts = verify(parser.parse_args().path)
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
    print(f"verified {sum(counts.values())} records {dict(counts)}")
