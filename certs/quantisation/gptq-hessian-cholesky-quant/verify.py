"""Verify the rational certificates from their defining equations."""

import json
from collections import Counter
from copy import deepcopy
from fractions import Fraction
from math import lcm
from pathlib import Path


class Rejected(ValueError):
    """A certificate or a recomputed invariant failed a check."""


def require(condition, message):
    if not condition:
        raise Rejected(message)


def fields(record, names):
    require(type(record) is dict and record.keys() == set(names.split()), "schema")


def array(values, length):
    require(type(values) is list and len(values) == length, "array length")
    return values


def rational(value):
    require(type(value) is str, "rational type")
    try:
        result = Fraction(value)
    except (ValueError, ZeroDivisionError, OverflowError) as error:
        raise Rejected("invalid rational") from error
    require(str(result) == value, "rational spelling")
    return result


def vector(values, length):
    return [rational(value) for value in array(values, length)]


def matrix(values, rows, cols):
    return [vector(row, cols) for row in array(values, rows)]


def closest(x):
    """Integer grid, even endpoint at a midpoint, also for negative x."""
    floor, rem = divmod(x.numerator, x.denominator)
    return floor + (2 * rem + (floor % 2) > x.denominator)


def dot(a, b):
    return sum((x * y for x, y in zip(a, b, strict=True)), Fraction(0))


def product(a, b):
    columns = list(zip(*b, strict=True))
    return [[dot(row, col) for col in columns] for row in a]


def inverse_spd(a):
    """Fraction-free elimination on [s A | s I], with s a common denominator.

    Left pivots are leading principal minors of s A. Eliminate above and
    below each pivot, dividing by the previous minor (exact division).
    The final augmented matrix is det(s A) [I | A^-1].
    """
    n = len(a)
    if not n:
        return []
    scale = lcm(*(x.denominator for row in a for x in row))
    z = [[int(scale * x) for x in row] + [scale * (i == j) for j in range(n)]
         for i, row in enumerate(a)]
    previous = 1
    for k in range(n):
        pivot = z[k][k]
        require(pivot > 0, "positive principal minor")
        for i in range(n):
            if i == k:
                continue
            coeff = z[i][k]
            for j in range(2 * n):
                val, rem = divmod(pivot * z[i][j] - coeff * z[k][j], previous)
                require(rem == 0, "fraction-free division")
                z[i][j] = val
        previous = pivot
    return [[Fraction(x, previous) for x in row[n:]] for row in z]


def delete(a, q):
    return [row[:q] + row[q + 1:] for i, row in enumerate(a) if i != q]


def contract(g, q):
    # Eliminate the pivot column by elementary row operations, then drop it.
    normalized = [v / g[q][q] for v in g[q]]
    result = []
    for i, row in enumerate(g):
        if i == q:
            continue
        swept = [x - row[q] * c for x, c in zip(row, normalized, strict=True)]
        require(swept.pop(q) == 0, "elimination")
        result.append(swept)
    return result


def check_singles(records, h, g, w, counts):
    n = len(h)
    for q, cert in enumerate(array(records, n)):
        fields(cert, "q delta step loss rtn reduced")
        require(type(cert["q"]) is int and cert["q"] == q, "column id")
        delta = w[q] - closest(w[q])
        require(rational(cert["delta"]) == delta, "rounding error")
        step = vector(cert["step"], n)
        pivot = g[q][q]
        require(step[q] == -delta, "constraint")
        require(step == [-delta * row[q] / pivot for row in g], "inverse column")
        grad = [dot(row, step) for row in h]
        require(all(gj == (-delta / pivot if j == q else 0)
                    for j, gj in enumerate(grad)), "stationarity")
        loss = rational(cert["loss"])
        rtn = rational(cert["rtn"])
        require(dot(step, grad) / 2 == loss == delta**2 / (2 * pivot), "optimal loss")
        require(rtn == h[q][q] * delta**2 / 2, "uncompensated loss")

        reduced = inverse_spd(delete(h, q))
        require(matrix(cert["reduced"], n - 1, n - 1) == reduced == contract(g, q),
                "inverse of deletion")
        coupling = h[q][:q] + h[q][q + 1:]
        gap = dot(coupling, [dot(row, coupling) for row in reduced])
        require(gap == h[q][q] - 1 / pivot and gap >= 0, "Schur identity")
        require((h[q][q] * pivot > 1) == any(coupling), "coupling")
        require(rtn - loss == gap * delta**2 / 2, "loss gap")
        require((rtn > loss) == (delta != 0 and any(coupling)), "strict improvement")
        counts["singles"] += 1
        counts["strict" if rtn > loss else "equal"] += 1


def check_factor(h, g, u, d):
    n = len(h)
    for i in range(n):
        require(d[i] > 0 and u[i][i] == 1 and not any(u[i][:i]), "unit upper LDL")
    du = [[s * x for x in row] for s, row in zip(d, u, strict=True)]
    require(product(zip(*u), du) == g, "factor reconstruction")
    # Distinct step vectors are H-orthogonal, even before quantization.
    metric = product(product(u, h), list(zip(*u)))
    require(all(metric[i][j] == (1 / d[i] if i == j else 0)
                for i in range(n) for j in range(n)), "orthogonality")


def check_paths(h, g, u, d, w, states, losses, counts):
    n = len(h)
    require(states[0] == w, "initial state")
    active = deepcopy(w)
    factored = deepcopy(w)
    sums = [Fraction(0) for _ in w]
    for q in range(n):
        pivot = g[0][0]
        require(d[q] == pivot and u[q][q:] == [row[0] / pivot for row in g],
                "pivot and multipliers")
        for i, (a, b) in enumerate(zip(active, factored, strict=True)):
            error = a[q] - closest(a[q])
            for j in range(q, n):
                a[j] -= error * g[j - q][0] / pivot
            # Independent row read. Include the unit diagonal in the update.
            shift = closest(b[q]) - b[q]
            factored[i] = [x + shift * c for x, c in zip(b, u[q], strict=True)]
            sums[i] += error * error / pivot
            counts["steps"] += 1
            counts["ties"] += abs(error) * 2 == 1
            counts["on_grid"] += error == 0
        require(active == states[q + 1] == factored, "sequential trace")
        g = contract(g, 0)
        require(g == inverse_spd([row[q + 1:] for row in h[q + 1:]]), "trailing inverse")
    for i, row in enumerate(active):
        require(all(v.denominator == 1 for v in row), "integer endpoint")
        diff = [x - y for x, y in zip(w[i], row, strict=True)]
        full = dot(diff, [dot(r, diff) for r in h])
        require(full == sums[i] == 2 * losses[i], "error decomposition")
        counts["rows"] += 1


def check_lazy(u, w, states, size):
    """Compute within a panel eagerly, touching the suffix only at its end."""
    batch = deepcopy(w)
    n = len(u)
    for start in range(0, n, size):
        end = min(n, start + size)
        errors = [[] for _ in batch]
        for q in range(start, end):
            for i, row in enumerate(batch):
                e = row[q] - closest(row[q])
                errors[i].append(e)
                for j in range(q, end):
                    row[j] -= e * u[q][j]
                require(row[:end] == states[q + 1][i][:end], "panel trace")
        right = product(errors, [row[end:] for row in u[start:end]])
        for row, update in zip(batch, right, strict=True):
            for j, change in enumerate(update, end):
                row[j] -= change
        require(batch == states[end], "block boundary")


def verify(record, n, kind):
    counts = Counter(systems=1)
    fields(record, "n kind x ridge w h inverse u d singles states losses")
    require(type(record["n"]) is int and record["n"] == n and record["kind"] == kind,
            "system identity")
    samples = {"dense": n + 1, "thin": max(1, n // 2), "diagonal": n, "stiff": n}[kind]
    x = matrix(record["x"], n, samples)
    ridge = rational(record["ridge"])
    require(ridge > 0, "damping")
    h = matrix(record["h"], n, n)
    require(all(h[i][j] == 2 * dot(a, b) + (ridge if i == j else 0)
                for i, a in enumerate(x) for j, b in enumerate(x)), "Gram matrix")
    g = matrix(record["inverse"], n, n)
    require(g == inverse_spd(h), "reference inverse")
    require(product(h, g) == [[int(i == j) for j in range(n)] for i in range(n)],
            "inverse identity")
    w = matrix(record["w"], 3, n)
    check_singles(record["singles"], h, g, w[0], counts)
    u = matrix(record["u"], n, n)
    d = vector(record["d"], n)
    check_factor(h, g, u, d)
    states = [matrix(a, 3, n) for a in array(record["states"], n + 1)]
    check_paths(h, g, u, d, w, states, vector(record["losses"], 3), counts)
    for size in range(1, n + 1):
        check_lazy(u, w, states, size)
        counts["blocks"] += 1
        counts["divisors"] += n % size == 0
    return counts


def reject_mutations(example):
    """Corrupt every scalar field in a small coupled system, one at a time."""
    def leaves(tree, prefix=()):
        if type(tree) is dict:
            for key, value in tree.items():
                yield from leaves(value, prefix + (key,))
        elif type(tree) is list:
            for idx, value in enumerate(tree):
                yield from leaves(value, prefix + (idx,))
        else:
            yield prefix, tree

    def must_reject(bad, location):
        try:
            verify(bad, 3, "dense")
        except Rejected:
            return
        raise RuntimeError(f"accepted corruption at {location}")

    count = 0
    for path, value in leaves(example):
        bad = deepcopy(example)
        parent = bad
        for key in path[:-1]:
            parent = parent[key]
        if path == ("kind",):
            changed = "thin"
        elif type(value) is int:
            changed = value + 1
        else:
            changed = str(Fraction(value) + 1)
        parent[path[-1]] = changed
        must_reject(bad, path)
        count += 1
    for field, changed in (("extra", []), ("ridge", "0"), ("d", []),
                           ("ridge", True), ("ridge", "2/2"), ("ridge", "1/0")):
        must_reject({**example, field: changed}, field)
        count += 1
    # Exercise the block reader in isolation, bypassing factor reconstruction.
    u = matrix(example["u"], 3, 3)
    w = matrix(example["w"], 3, 3)
    states = [matrix(a, 3, 3) for a in example["states"]]
    for column in (1, 2):
        bad_u = deepcopy(u)
        bad_u[0][column] += 1
        try:
            check_lazy(bad_u, w, states, 2)
        except Rejected as error:
            require(str(error) == ("panel trace" if column == 1 else "block boundary"),
                    "unexpected lazy rejection")
            count += 1
        else:
            raise RuntimeError("accepted corrupted lazy update")
    return count


def main():
    path = Path(__file__).resolve().parent / "data" / "systems.jsonl"
    kinds = ("dense", "thin", "diagonal", "stiff")
    expected = [(n, k) for n in range(1, 13) for k in kinds]
    total = Counter()
    with path.open(encoding="ascii") as stream:
        for line, (n, kind) in zip(stream, expected, strict=True):
            record = json.loads(line)
            require(line == json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n",
                    "noncanonical record")
            try:
                total.update(verify(record, n, kind))
            except Rejected as error:
                raise Rejected(f"{kind} n={n}: {error}") from error
            if (n, kind) == (3, "dense"):
                total["mutations"] = reject_mutations(record)
    require(all(total[k] > 0 for k in ("strict", "equal", "ties", "on_grid")), "coverage")
    print("rational PASS", *(f"{key}={val}" for key, val in sorted(total.items())),
          "residual=0")


if __name__ == "__main__":
    main()
