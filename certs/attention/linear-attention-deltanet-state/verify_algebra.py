"""Check algebra.jsonl by state updates, elimination and matrix identities."""

import json
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations
from math import factorial
from pathlib import Path


class InvalidCertificate(ValueError):
    pass


def require(ok, reason):
    if not ok:
        raise InvalidCertificate(reason)


def decode(value, shape):
    if shape:
        require(type(value) is list and len(value) == shape[0], "bad dimensions")
        return [decode(x, shape[1:]) for x in value]
    require(type(value) is str, "rational must be a string")
    try:
        number = Q(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise InvalidCertificate("invalid rational") from exc
    require(str(number) == value, "noncanonical rational")
    return number


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def apply(matrix, x):
    return [dot(row, x) for row in matrix]


def transpose(matrix):
    return list(zip(*matrix, strict=True))


def product(left, right):
    columns = transpose(right)
    return [[dot(row, column) for column in columns] for row in left]


def determinant(matrix):
    rows = [row.copy() for row in matrix]
    det = Q(1)
    for i, row in enumerate(rows):
        if not row[i]:
            pivot = next((j for j in range(i + 1, len(rows)) if rows[j][i]), None)
            if pivot is None:
                return Q(0)
            rows[i], rows[pivot] = rows[pivot], row
            row = rows[i]
            det = -det
        det *= row[i]
        for lower in rows[i + 1:]:
            factor = lower[i] / row[i]
            for j in range(i, len(rows)):
                lower[j] -= factor * row[j]
    return det


def memory(keys, beta, old, new, first, delta, hebb):
    require(all(dot(x, y) == 0 for x, y in combinations(keys, 2)), "orthogonality")
    require(all(b * dot(k, k) == 1 for k, b in zip(keys, beta, strict=True)), "reciprocal norm")
    require(all(any(x) and x != y for x, y in zip(old, new, strict=True)), "trivial rewrite")
    states = [[[Q(0)] * len(keys[0]) for _ in old[0]] for _ in range(2)]
    for rewriting, values in enumerate((old, new)):
        for i, value in enumerate(values):
            for additive, state in enumerate(states):
                for row, target in zip(state, value, strict=True):
                    error = target if additive else target - dot(row, keys[i])
                    for j, component in enumerate(keys[i]):
                        row[j] += beta[i] * error * component

                # Inspect every slot after each write, including empty ones.
                for slot, key in enumerate(keys):
                    observed = apply(state, key)
                    if rewriting and slot <= i:
                        residual = [y - v for y, v in zip(observed, new[slot], strict=True)]
                        expected = old[slot] if additive else [0] * len(value)
                        require(residual == expected, "overwrite residual")
                    elif rewriting or slot <= i:
                        require(observed == old[slot], "stored value")
                    else:
                        require(not any(observed), "unwritten slot")
        expected_states = [delta, hebb] if rewriting else [first, first]
        require(states == expected_states, "state mismatch")


def capacity(keys, values, c, residual):
    require(determinant(keys[:-1]) != 0, "key span")
    require(all(dot(x, y) for x, y in combinations(keys, 2)), "nonorthogonal example")
    require(all(c) and not any(apply(transpose(keys), c)), "key dependence")
    require(apply(transpose(values), c) == residual, "value dependence")
    d = len(keys) - 1
    require(residual[0] == Q(factorial(d), (d + 2)**d), "nonzero obstruction")


def spectrum(rate, key, beta, H, basis, eigenvalue, growth_norm2=None):
    d = len(key)
    norm2 = dot(key, key)
    require(norm2 > 0 and beta * norm2 == rate, "rate")
    require(eigenvalue == 1 - beta * norm2, "eigenvalue")
    require(basis[0] == key and determinant(basis) != 0, "full eigenbasis")
    for i, vector in enumerate(basis):
        if i:
            require(dot(key, vector) == 0 and apply(H, vector) == vector, "fixed vector")
        else:
            require(apply(H, vector) == [eigenvalue * x for x in key], "key eigenvector")

    identity = [[int(i == j) for j in range(d)] for i in range(d)]
    for i, row in enumerate(H):
        expected = [identity[i][j] - beta * key[i] * key[j] for j in range(d)]
        require(row == expected, "transition matrix")
    require(determinant(H) == eigenvalue, "determinant")
    require((abs(eigenvalue) <= 1) == (0 <= rate <= 2), "nonexpansion")
    if rate < 0:
        require(eigenvalue > 1, "negative step")
    elif rate == 0:
        require(H == identity, "zero step")
    elif rate < 1:
        require(0 < eigenvalue < 1, "positive contraction")
    elif rate == 1:
        require(eigenvalue == 0 and product(H, H) == H, "projection")
    elif rate < 2:
        require(-1 < eigenvalue < 0, "negative contraction")
    elif rate == 2:
        gram = product(transpose(H), H)
        require(eigenvalue == -1 and gram == identity, "reflection")
    else:
        require(eigenvalue < -1, "instability")
        state = [key, [-2 * x for x in key]]
        for t, expected in enumerate(growth_norm2):
            if t:
                state = product(state, H)
                require(expected == growth_norm2[t - 1] * eigenvalue**2, "growth ratio")
            require(sum(dot(row, row) for row in state) == expected, "squared norm")


def verify(record, kind, d, parameter):
    if kind == "memory":
        m = parameter
        shapes = dict(keys=(m, d), beta=(m,), old=(m, 3), new=(m, 3),
                      first=(3, d), delta=(3, d), hebb=(3, d))
    elif kind == "capacity":
        shapes = dict(keys=(d + 1, d), values=(d + 1, d), c=(d + 1,), residual=(d,))
    else:
        shapes = dict(key=(d,), beta=(), H=(d, d), basis=(d, d), eigenvalue=())
        if parameter > 2:
            shapes["growth_norm2"] = (33,)
    require(type(record) is dict and record.get("kind") == kind, "wrong family")
    require(record.keys() == shapes.keys() | {"kind"}, "wrong fields")
    args = {k: decode(record[k], shape) for k, shape in shapes.items()}
    if kind == "spectrum":
        spectrum(parameter, **args)
    elif kind == "memory":
        memory(**args)
    else:
        capacity(**args)


def perturb(value):
    """Increment one rational leaf at a time, retaining valid encoding."""
    if type(value) is list:
        for i, item in enumerate(value):
            for changed in perturb(item):
                yield value[:i] + [changed] + value[i + 1:]
    else:
        yield str(Q(value) + 1)


def mutations(record):
    for name, value in record.items():
        yield {k: v for k, v in record.items() if k != name}
        if name != "kind":
            for changed in perturb(value):
                yield {**record, name: changed}
    if record["kind"] == "spectrum":
        for bad in (True, 0.5, "1/0", "2/2", []):
            yield {**record, "beta": bad}


def schedule():
    for d in range(1, 9):
        for m in range(1, d + 1):
            yield "memory", d, m
        yield "capacity", d, None
        for twice_rate in (-2, 0, 1, 2, 3, 4, 5):
            yield "spectrum", d, Q(twice_rate, 2)


def main():
    counts = Counter()
    path = Path(__file__).parent / "data" / "algebra.jsonl"
    lines = path.read_bytes().splitlines(keepends=True)
    for line, spec in zip(lines, schedule(), strict=True):
        record = json.loads(line)
        canonical = json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
        require(line == canonical.encode(), "noncanonical line")
        verify(record, *spec)
        kind, d, parameter = spec
        counts[kind] += 1
        if kind == "memory":
            counts["overwrites"] += parameter
            counts["slot_checks"] += 4 * parameter**2
        if d == 3:
            for bad in mutations(record):
                try:
                    verify(bad, *spec)
                except InvalidCertificate:
                    counts["mutations"] += 1
                else:
                    raise RuntimeError(f"undetected {kind} mutation")
    print("algebra PASS", *(f"{k}={v}" for k, v in sorted(counts.items())),
          "recall_residual=0 hebb_residual=old")


if __name__ == "__main__":
    main()
