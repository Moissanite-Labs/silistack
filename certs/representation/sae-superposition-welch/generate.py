"""Build canonical witnesses. No verifier or native code is used here."""

import argparse
import json
import struct
from fractions import Fraction as F
from itertools import combinations, product
from math import comb
from pathlib import Path


def transpose(rows):
    return [list(col) for col in zip(*rows, strict=True)]


def dot(a, b):
    return sum((x*y for x, y in zip(a, b, strict=True)), F())


def matvec(matrix, v):
    return [dot(row, v) for row in matrix]


def identity(n, scale=1):
    return [[F(scale if i == j else 0) for j in range(n)] for i in range(n)]


def hadamard(n):
    return [[F((-1) ** (i & j).bit_count()) for j in range(n)] for i in range(n)]


def simplex(n):
    return hadamard(n)[1:]


def hyperplane(n):
    return [[x - F(1, n) for x in row] for row in identity(n)]


def steiner():
    # Every vertex of the complete graph on four points supplies a simplex.
    h = hadamard(4)
    blocks = [iter(h[1:]) for _ in range(4)]
    frame, complement = [], []
    for i, j in combinations(range(4), 2):
        u, v = next(blocks[i]), next(blocks[j])
        row = [F()] * 16
        row[4*i:4*i+4] = u
        row[4*j:4*j+4] = v
        frame.append(row)
        diff = row.copy()
        diff[4*j:4*j+4] = [-x for x in v]
        complement.append(diff)
    for start in (0, 8):
        for sign in (1, -1):
            row = [F()] * 16
            row[start:start+8] = h[0] + [F(sign)] * 4
            complement.append(row)
    return frame, complement


def grid():
    points = list(product(range(3), repeat=2))
    rows = [[3] + [1]*9]
    for a in points:
        rows.append([1] + [3 if a == b else 1 if a[0] == b[0] or a[1] == b[1]
                           else -1 for b in points])
    return [[F(x, 6) for x in row] for row in rows]


def conference_50():
    """Four parallel classes in the affine plane of order seven."""
    # Seven orthogonal blocks of norm squared 7. Send the first four
    # rows to the four class indicators by exact Householder reflections.
    block = [[2, 1, 1, 1], [-1, 2, -1, 1], [-1, 1, 2, -1], [-1, -1, 1, 2]]
    basis = [[F(block[i % 4][j % 4] if i//4 == j//4 else 0)
              for j in range(28)] for i in range(28)]
    for i in range(4):
        delta = [x - int(j//7 == i) for j, x in enumerate(basis[i])]
        norm = dot(delta, delta)
        for j in range(i, 28):
            alpha = 2 * dot(basis[j], delta) / norm
            basis[j] = [x - alpha*y for x, y in zip(basis[j], delta)]
    # Each new contrast has norm squared 14 and sums to zero within
    # each class. Each of its 28 coefficients indexes a line of 7 points.
    points = list(product(range(7), repeat=2))
    result = [[F(7)] + [F(1)]*49]
    for i in range(4, 28, 2):
        for sign in (1, -1):
            u = [x + sign*y for x, y in zip(basis[i], basis[i+1])]
            result.append([F()] + [u[x] + u[7+y] + u[14+(x+y)%7] + u[21+(x+2*y)%7]
                                   for x, y in points])
    return result


def frame(name, w, d=None, projector=None):
    d = d or len(w)
    cols = transpose(w)
    m = len(cols)
    c = dot(cols[0], cols[0])
    squares = [dot(a, b)**2 for a, b in combinations(cols, 2)]
    trace2 = 2*sum(squares) + m*c*c
    avg = sum(squares) / (len(squares)*c*c)
    peak = max(squares) / (c*c)
    bound = F(m-d, d*(m-1))
    return dict(kind="frame", name=name, d=d, w=w, projector=projector or identity(d),
                c=c, trace2=trace2, average2=avg, peak2=peak, welch2=bound,
                slack=trace2 - (m*c)**2/d, spread=peak-avg, tight=avg == bound,
                equiangular=peak == avg, etf=peak == bound)


def frames():
    for d in (2, 3, 4, 5, 7, 15):
        if d in (2, 4, 5):
            p = hyperplane(d+1)
            yield frame(f"simplex-{d}", p, d, p)
        else:
            yield frame(f"simplex-{d}", simplex(d+1))
    a, b = steiner()
    yield frame("steiner", a)
    yield frame("steiner-complement", b)
    p = grid()
    yield frame("grid", p, 5, p)
    yield frame("affine-plane", conference_50())
    # Attain each combination of the two equality conditions.
    yield frame("two-bases", identity_union(4, 2))
    yield frame("deleted-atom", [row[:-1] for row in a])
    yield frame("generic", transpose([[F(1), F()], [F(), F(1)], [F(3, 5), F(4, 5)]]))
    # A Paley conference matrix encodes a Gram over Q(sqrt(5)).
    paley = [[0] + [1]*5]
    for i in range(5):
        paley.append([1] + [0 if i == j else 1 if (i-j) % 5 in (1, 4)
                            else -1 for j in range(5)])
    yield dict(name="paley", kind="conference", d=3, conference=paley, welch2=F(1, 5))
    for d, m, reason in [(2, 3, "simplex-determinant"), (4, 5, "simplex-determinant"),
                         (5, 6, "simplex-six"), (3, 6, "nonsquare"), (5, 10, "grid-form")]:
        yield dict(name=f"rational-obstruction-{d}-{m}", kind="obstruction", d=d, m=m,
                   reason=reason, welch2=F(m-d, d*(m-1)))
    for d in (2, 3, 4, 5, 7):
        atoms = identity(d)
        for i, j in combinations(range(d), 2):
            col = [F()] * d
            col[i], col[j] = F(3, 5), F(4, 5)
            atoms.append(col)
        atoms.append([F(3, 5), F(-4, 5)] + [F()]*(d-2))
        weights = [F()] * len(atoms)
        weights[0], weights[1], weights[d], weights[-1] = F(18), F(32), F(-25), F(-25)
        yield dict(name=f"gerzon-{d}", kind="gerzon", d=d, w=transpose(atoms),
                   dependency=weights)


def identity_union(n, scale):
    return [a+b for a, b in zip(identity(n, scale), hadamard(n))]


def code(w, values):
    return [F(values.get(i, 0)) for i in range(len(w[0]))]


def example(name, kind, w, z):
    atoms = transpose(w)
    x = matvec(w, z)
    c = dot(atoms[0], atoms[0])
    peak = max(abs(dot(a, b)) for a, b in combinations(atoms, 2))
    return dict(name=name, kind=kind, w=w, z=z, x=x, c=c, corr=matvec(atoms, x),
                peak2=(peak/c)**2)


def pursuit(name, w, values, threshold=True):
    """Generate the OMP path and an interpolating dual by orthogonalisation."""
    z = code(w, values)
    a = transpose(w)
    k = len(values)
    row = example(name, "recovery" if threshold else "pursuit", w, z)
    c = row["c"]
    sums = [F()] * (k+1)
    for i, atom in enumerate(a):
        edges = sorted(abs(dot(atom, col)) for j, col in enumerate(a) if j != i)
        for t in range(1, k+1):
            sums[t] = max(sums[t], sum(edges[-t:]) / c)
    orthogonal, order = [], []
    residual = row["x"]
    dual = [F()] * len(w)
    for _ in range(k):
        scores = list(map(abs, matvec(a, residual)))
        selected = scores.index(max(scores))
        order.append(selected)
        u = a[selected]
        for q in orthogonal:
            beta = dot(u, q) / dot(q, q)
            u = [x - beta*y for x, y in zip(u, q)]
        orthogonal.append(u)
        alpha = dot(residual, u) / dot(u, u)
        residual = [x - alpha*y for x, y in zip(residual, u)]
        gamma = (1 - dot(dual, a[selected])) / dot(u, u)
        dual = [x + gamma*y for x, y in zip(dual, u)]
    margin = 1 - max(abs(dot(dual, atom)) for i, atom in enumerate(a) if not z[i])
    row.update(k=k, babel=[s*s for s in sums], supports=comb(len(a), k), omp=order,
               zhat=z, v=dual, margin=margin)
    if threshold:
        tau = c * min(filter(bool, z)) * (F(k, 2*k-1) if k > 1 else (1+sums[1])/2)
        row.update(tau=tau, jump=[s if s > tau else F() for s in row["corr"]])
    return row


def single(x):
    return struct.unpack(">f", struct.pack(">f", float(x)))[0]


def rounded(a, x):
    acc = 0.0
    for u, v in zip(a, x):
        acc = single(acc + single(u*v))
    return F(acc)


def recovery():
    a, b = steiner()
    yield pursuit("singleton", a, {9: F(2, 7)})
    yield pursuit("complement-pair", b, {2: 1, 9: F(3, 2)})
    yield pursuit("equal-pair", simplex(8), {2: 1, 6: 1})
    yield pursuit("triple", simplex(8), {0: F(5, 4), 1: 1, 4: 1})
    yield pursuit("five", simplex(16), {0: 1, 3: F(7, 6), 6: 1, 8: F(4, 3), 9: 1})
    yield pursuit("mixed-bases", identity_union(16, 4), {2: F(7, 6), 23: 1})
    yield pursuit("large-range", b, {1: 100, 9: F(1, 3)}, False)
    yield pursuit("uneven-triple", simplex(8), {0: 99, 2: 1, 7: 1}, False)
    # Flip the last two tetrahedron columns. The all-ones dependence
    # becomes a difference of two nonnegative codes.
    for d in (2, 3):
        base = hyperplane(3) if d == 2 else simplex(4)
        w = [r[:2] + [-x for x in r[2:]] for r in base]
        z = code(w, {0: 1, 1: 1})
        other = code(w, dict.fromkeys(range(2, d+1), 1))
        yield dict(example(f"collision-{d}", "collision", w, z), other=other, k=2)
        row = example(f"no-threshold-{d}", "threshold", w, z)
        tau = min(row["corr"][:2])/2
        yield dict(row, k=2, tau=tau, jump=[s if s > tau else F() for s in row["corr"]])
    # Both coherence tests pass, yet no threshold can isolate the pair.
    signed = [r[:2] + [-r[2]] + r[3:] for r in simplex(8)]
    values = {0: 5, 1: 1}
    yield pursuit("separated-omp", signed, values, False)
    row = example("inseparable-scores", "threshold", signed, code(signed, values))
    yield dict(row, k=2, tau=F(1), jump=[s if s > 1 else F() for s in row["corr"]])
    for name, w, values, lam in [
            ("orthogonal", identity(5, F(3, 2)), {1: 1, 2: 2, 4: 3}, F(2, 3)),
            ("tight-union", identity_union(16, 4), {0: 1, 1: 1}, F(10))]:
        z = code(w, values)
        row = example(name, "shrinkage", w, z)
        optimum = [max(F(), x - lam/row["c"]) for x in z]
        error = matvec(w, [x-y for x, y in zip(z, optimum)])
        yield dict(row, lam=lam, optimum=optimum, loss=dot(error, error)/2, topk=z)
    # One large product or two equal products reach 2^26. The next
    # three contributions are -1, -2, -2, each lost on accumulation.
    first = [[8192, 1, 1, 2], [8192, -1, -2, -1], [-8192, -1, 2, 1],
             [-8192, 2, 1, 1], [-8192, 1, -1, 2]]
    u = [8192, 0, 1, 1, 2, 0, 0, 0, 0, 0]
    pair = [u, [0, 8192, 0, 0, 0, 1, 1, 2, 0, 0],
            [4096, 4096, -1, -2, -1, 0, 0, 0, 4096, 4096]]
    pair.extend(u[-i:] + u[:-i] for i in range(2, 10))
    for k, columns in enumerate((first, pair), 1):
        w = transpose([[F(x) for x in col] for col in columns])
        z = code(w, dict.fromkeys(range(k), 1))
        row = example(f"rounding-{k}", "binary32", w, z)
        yield dict(row, tau=F(2**26-4), rounded=[rounded(a, row["x"]) for a in transpose(w)],
                   index=k)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="destination for the two JSONL files")
    path = parser.parse_args().directory
    path.mkdir(parents=True, exist_ok=True)
    for source in (frames, recovery):
        lines = [json.dumps(row, default=str, sort_keys=True, separators=(",", ":"))
                 for row in source()]
        (path / (source.__name__ + ".jsonl")).write_bytes(("\n".join(lines)+"\n").encode())


if __name__ == "__main__":
    main()
