"""Exact summed cross-entropy gradients and peak live logit elements.

Evaluate affine heads at W = (ln 2) A, b = (ln 2) d with integer A, d, H.
Logits are stored in units of ln 2. The gradients of W and b are rational,
and the gradient of the shared H is represented by its coefficient of ln 2.
"""

from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction
from itertools import product


@dataclass
class Result:
    peak: int
    dw: list
    db: list
    dh: list


def fixture(n, v, width, k):
    hidden = [[(3 * t + i * (t + 1)) % 5 - 2 for i in range(width)] for t in range(n)]
    heads = []
    for h in range(k):
        a = [[((j + 1) * (h + i + 2) + i) % 7 - 3 for i in range(width)] for j in range(v)]
        d = [(j + 2 * h) % 5 - 2 for j in range(v)]
        labels = [(t + h + 1) % v for t in range(n)]
        heads.append((a, d, labels))
    return hidden, heads


def simultaneous(hidden, heads):
    """Keep all k matrices live. Differentiate log(sum(exp(z))) and -z[y]."""
    blocks = [
        [[sum(u * w for u, w in zip(x, row)) + bias for row, bias in zip(a, d)]
         for x in hidden]
        for a, d, _ in heads
    ]
    peak = sum(len(row) for block in blocks for row in block)
    result = Result(peak, [], [], [[0] * len(x) for x in hidden])
    for block, (a, _, labels) in zip(blocks, heads):
        dw = [[0] * len(row) for row in a]
        db = [0] * len(a)
        for t, (row, y, x) in enumerate(zip(block, labels, hidden)):
            offset = min(row)
            mass = [1 << (value - offset) for value in row]
            total = sum(mass)
            for i, column in enumerate(zip(*a)):
                numerator = sum(w * m for w, m in zip(column, mass))
                result.dh[t][i] += Fraction(numerator, total) - column[y]
            for j, m in enumerate(mass):
                db[j] += Fraction(m, total)
                for i, u in enumerate(x):
                    dw[j][i] += Fraction(m * u, total)
            db[y] -= 1
            for i, u in enumerate(x):
                dw[y][i] -= u
        result.dw.append(dw)
        result.db.append(db)
    return result


def sequential(hidden, heads):
    """Backpropagate softmax(z) minus the label, then release each block."""
    result = Result(0, [], [], [[0] * len(x) for x in hidden])
    for a, d, labels in heads:
        block = [d.copy() for _ in hidden]
        for t, x in enumerate(hidden):
            for i, u in enumerate(x):
                for j in range(len(d)):
                    block[t][j] += u * a[j][i]
        result.peak = max(result.peak, sum(map(len, block)))
        dw = [[0] * len(row) for row in a]
        db = [0] * len(d)
        for t, y in enumerate(labels):
            mass = [Fraction(2) ** value for value in block[t]]
            total = sum(mass)
            for j in range(len(d)):
                error = mass[j] / total - int(j == y)
                db[j] += error
                for i, u in enumerate(hidden[t]):
                    dw[j][i] += error * u
                    result.dh[t][i] += error * a[j][i]
        result.dw.append(dw)
        result.db.append(db)
        del block
    return result


def compare(eager, stream, k, elements):
    if eager.peak != k * elements or stream.peak != elements:
        raise ValueError("peak")
    for field in ("dw", "db", "dh"):
        if getattr(eager, field) != getattr(stream, field):
            raise ValueError(field)


def inject_faults(eager, stream, k, elements):
    caught = 0
    for field in ("peak", "dw", "db", "dh"):
        corrupt = deepcopy(stream)
        if field == "peak":
            corrupt.peak += elements
        else:
            leaf = getattr(corrupt, field)
            while isinstance(leaf[0], list):
                leaf = leaf[0]
            leaf[0] += Fraction(1, 101)
        try:
            compare(eager, corrupt, k, elements)
        except ValueError as exc:
            if str(exc) != field:
                raise
            caught += 1
        else:
            raise RuntimeError(f"undetected training fault in {field}")
    return caught


def main():
    shapes = [(1, 1, 2, 1), (2, 3, 5, 3), (3, 2, 7, 4)]
    depths = (1, 2, 3, 4, 8)
    components = faults = 0
    for (batch, length, v, width), k in product(shapes, depths):
        n = batch * length
        hidden, heads = fixture(n, v, width, k)
        eager = simultaneous(hidden, heads)
        stream = sequential(hidden, heads)
        compare(eager, stream, k, n * v)
        count = sum(len(row) for matrix in [*stream.dw, stream.db, stream.dh] for row in matrix)
        if count != k * v * (width + 1) + n * width:
            raise ValueError("incomplete gradient")
        components += count
        faults += inject_faults(eager, stream, k, n * v)
    print(f"training cases={len(shapes) * len(depths)} gradient_components={components} "
          f"max_abs_difference=0 peak_ratio=k depths={depths} mutations_caught={faults}")


if __name__ == "__main__":
    main()
