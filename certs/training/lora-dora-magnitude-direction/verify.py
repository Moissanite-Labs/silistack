"""Recompute the certificates from the serialized inputs, without producer code."""

from collections import Counter
from copy import deepcopy
from fractions import Fraction as Q
from hashlib import sha256
from math import isqrt
from pathlib import Path
import json
import sys


ROOT = Path(__file__).resolve().parent


class Invalid(ValueError):
    """A certificate violates its schema or a mathematical claim."""


class Singular(Invalid):
    """A zero column has no distinguished unit vector."""


def require(condition, message):
    if not condition:
        raise Invalid(message)


def scalar(value):
    require(type(value) is str, "rational must be a string")
    try:
        number = Q(value)
    except (ValueError, ZeroDivisionError) as error:
        raise Invalid("unreadable rational") from error
    require(str(number) == value, "noncanonical rational")
    return number


def vector(data, n):
    require(type(data) is list and len(data) == n, "vector length")
    return [scalar(x) for x in data]


def matrix(data, rows, cols):
    require(type(data) is list and len(data) == rows, "matrix height")
    return [vector(row, cols) for row in data]


def width(data):
    require(type(data) is list and data and type(data[0]) is list and data[0],
            "empty matrix")
    return len(data[0])


def transpose(a):
    return [list(col) for col in zip(*a, strict=True)]


def dot(x, y):
    return sum((a * b for a, b in zip(x, y, strict=True)), Q(0))


def times(k, x):
    return [k * a for a in x]


def plus(x, y):
    return [a + b for a, b in zip(x, y, strict=True)]


def minus(x, y):
    return [a - b for a, b in zip(x, y, strict=True)]


def apply(a, x):
    return [dot(row, x) for row in a]


def product(a, b):
    return transpose([apply(a, col) for col in transpose(b)])


def rank(a):
    """Count rational pivots, allowing skipped columns and row exchanges."""
    rows = [row.copy() for row in a]
    k = 0
    for j in range(len(rows[0])):
        pivot = next((i for i in range(k, len(rows)) if rows[i][j]), None)
        if pivot is None:
            continue
        rows[pivot], rows[k] = rows[k], rows[pivot]
        for i in range(k + 1, len(rows)):
            if rows[i][j]:
                factor = rows[i][j] / rows[k][j]
                rows[i] = minus(rows[i], times(factor, rows[k]))
        k += 1
    return k


def norm(x):
    square = dot(x, x)
    result = Q(isqrt(square.numerator), isqrt(square.denominator))
    require(result * result == square, "irrational column norm")
    return result


def direction(v):
    c = norm(v)
    if not c:
        raise Singular("zero column")
    return times(1 / c, v)


def coupling(base, new):
    c0, c = norm(base), norm(new)
    require(c0 > 0 and c > 0, "angle with a zero vector")
    dm = c - c0
    dd = 1 - dot(base, new) / (c0 * c)
    delta = minus(new, base)
    require(0 <= dd <= 2, "cosine range")
    require(dot(delta, delta) == dm**2 + 2 * c0 * c * dd, "cosine law")
    return dm, dd


def split(v, m, g):
    """Build the Jacobian and apply its transpose, independently of the claims."""
    c, u = norm(v), direction(v)
    jac = [[(int(i == j) - x * y) / c for j, y in enumerate(u)]
           for i, x in enumerate(u)]
    require(jac == transpose(jac), "Jacobian symmetry")
    require(apply(jac, v) == [0] * len(v), "Jacobian radial kernel")
    require(product(jac, jac) == [times(1 / c, row) for row in jac], "J²")
    require(sum(row[i] for i, row in enumerate(jac)) * c == len(v) - 1,
            "projector trace")
    dm = dot(g, u)
    dv = times(m, apply(transpose(jac), g))
    require(dot(dv, v) == 0, "gradient tangency")
    if m == 0:
        require(not any(dv), "zero magnitude kills the directional derivative")
        return dm, dv
    require(plus(times(dm, u), times(c / m, dv)) == g, "gradient reconstruction")
    require(dm**2 + (c / m)**2 * dot(dv, dv) == dot(g, g), "gradient energy")
    return dm, dv


def budget(rows, cols, r):
    """Count trainable scalars. A relative overhead at r=0 is undefined."""
    lora = r * (rows + cols)
    dora = lora + cols
    full = rows * cols
    overhead = Q(cols, lora) if lora else None
    return lora, dora, full, overhead


def check_geometry(record, stats):
    require(record.keys() == set("w0 b a m g c0 c unit merged dm dv delta_m delta_d x out".split()),
            "geometry fields")
    n = width(record["w0"])
    d, r = len(record["w0"]), width(record["b"])
    require(0 < r < min(d, n), "factor dimensions")
    w0 = matrix(record["w0"], d, n)
    b, a = matrix(record["b"], d, r), matrix(record["a"], r, n)
    g, unit, merged, dv = (matrix(record[key], d, n) for key in ("g", "unit", "merged", "dv"))
    keys = ("m", "c0", "c", "dm", "delta_m", "delta_d", "x")
    m, c0, c, dm, delta_m, delta_d, x = (vector(record[key], n) for key in keys)
    out = vector(record["out"], d)
    require(all(m), "energy certificate needs nonzero m")
    require(apply(merged, x) == out, "merged inference")
    update = product(b, a)
    require(rank(update) == r, "effective update rank")
    lora, dora, full, overhead = budget(d, n, r)
    counted = sum(map(len, b + a))
    require((lora, dora, full) == (counted, counted + len(m), sum(map(len, w0))),
            "trainable counts")
    require(1 + overhead == Q(dora, lora), "relative overhead")
    # Compute initialization with an actual zero left factor and the original A.
    initial = product([[Q(0)] * r for _ in range(d)], a)
    cols = zip(*map(transpose, (w0, update, g, unit, merged, dv, initial)), strict=True)
    for j, (base, step, upstream, u, weight, grad, zero) in enumerate(cols):
        v = plus(base, step)
        require(c0[j] == norm(base) > 0 and c[j] == norm(v) > 0, "column norms")
        init = plus(base, zero)
        require(times(c0[j], direction(init)) == init == base, "initialization")
        require(direction(v) == u and dot(u, u) == 1, "unit column")
        require(times(m[j], u) == weight and norm(weight) == abs(m[j]), "DoRA merge")
        require(coupling(base, v) == (delta_m[j], delta_d[j]), "LoRA changes")
        radial, angular = coupling(base, weight)
        expected = delta_d[j] if m[j] > 0 else 2 - delta_d[j]
        require((radial, angular) == (abs(m[j]) - c0[j], expected), "DoRA changes")
        # Check the closed forms before the full differential calculation.
        require(dm[j] == dot(upstream, u), "magnitude derivative")
        tangent = minus(upstream, times(dm[j], u))
        require(grad == times(m[j] / c[j], tangent), "direction derivative")
        require(split(v, m[j], upstream) == (dm[j], grad), "Jacobian pullback")
        stats["columns"] += 1
        stats["mixed_changes"] += bool(delta_m[j] and delta_d[j])
        stats["negative_m"] += m[j] < 0
        stats["parallel"] += bool(dm[j] and not any(grad))
        stats["tangent"] += bool(not dm[j] and any(grad))
    # Independent evaluation on the input vector, with all scaling before A.
    z = [m[j] * x[j] / c[j] for j in range(n)]
    require(plus(apply(w0, z), apply(b, apply(a, z))) == out, "factored inference")
    v_rows = [plus(row, step) for row, step in zip(w0, update, strict=True)]
    require(rank(w0) == rank(v_rows) == min(d, n), "maximal rank endpoints")
    stats["geometry"] += 1
    stats["small_rank"] += (r == 1 and min(d, n) >= 12)
    stats["fractional"] += any(t.denominator != 1 for row in w0 for t in row)
    stats["rank_max"] = max(stats["rank_max"], r)
    check_collinear(w0, stats)


def check_collinear(w0, stats):
    """Rescale one column with an actual rank-one update and probe its gradient."""
    n, d = len(w0[0]), len(w0)
    j = n // 2
    base = transpose(w0)[j]
    selector = [Q(k == j) for k in range(n)]
    a = [selector]
    for s in (Q(7, 3), Q(-2, 5), Q(0)):
        b = [[(s - 1) * t] for t in base]
        update = product(b, a)
        require(rank(update) == 1, "collinear rank")
        v = plus(base, apply(update, selector))
        require(v == times(s, base), "collinear column")
        if s == 0:
            require(norm(v) == 0 and not any(v), "cancellation")
            try:
                direction(v)
            except Singular:
                stats["singular"] += 1
            else:
                raise Invalid("normalized a zero column")
            continue
        m = norm(base)
        sign = 1 if s > 0 else -1
        require(times(m, direction(v)) == times(sign, base), "collinear collapse")
        require(coupling(base, v) == ((abs(s) - 1) * m, 1 - sign), "collinear changes")
        alpha = Q(-11, 7)
        g = times(alpha, direction(v))
        require(split(v, m, g) == (alpha, [0] * d), "radial annihilation")
        # G is supported on j. For LoRA, dB=GA^T and dA=B^TG.
        dense = product([[t] for t in g], a)
        require(product(dense, transpose(a)) == [[t] for t in g], "LoRA dB")
        coefficient = (s - 1) * sign * alpha * m
        require(coefficient and product(transpose(b), dense) == [times(coefficient, selector)],
                "LoRA dA")
        stats["collapse"] += 1


def check_scaling(record, stats):
    require(record.keys() == {"w0", "s", "errors"}, "scaling fields")
    d = width(record["w0"])
    w0 = matrix(record["w0"], d, d)
    s = vector(record["s"], d)
    errors = vector(record["errors"], d + 1)
    require(rank(w0) == d and len(set(s)) == d, "independent columns and distinct scales")
    require(all(t > 0 and t != 1 for t in s), "positive nonidentity scales")
    base = transpose(w0)
    target = [times(t, x) for x, t in zip(base, s, strict=True)]
    delta = [minus(y, x) for x, y in zip(base, target, strict=True)]
    require([plus(x, step) for x, step in zip(base, delta, strict=True)] == target,
            "unrestricted dense update")
    require(rank(delta) == d, "rescaling rank")
    require(budget(d, d, 0) == (0, d, d * d, None), "rank-zero budget")
    for x, y, t in zip(base, target, s, strict=True):
        m = t * norm(x)
        require(times(m, direction(x)) == y, "magnitude-only representation")
        require(coupling(x, y) == (m - norm(x), 0), "pure radial change")
    # delta is stored by columns. Its Gram matrix gives the squared spectrum.
    gram = product(delta, transpose(delta))
    require(all(gram[i][j] == 0 for i in range(d) for j in range(d) if i != j),
            "Gram matrix must be diagonal")
    order = sorted(range(d), key=lambda i: gram[i][i], reverse=True)
    spectrum = [gram[i][i] for i in order]
    require(spectrum[-1] > 0, "positive spectrum")
    for r, claimed in enumerate(errors):
        # The projector bound in the README is valid for every rank <= r.
        # Attain the tail sum with B = retained columns and A = selector rows.
        tail = sum(spectrum[r:], Q(0))
        require(tail == claimed and (tail > 0 if r < d else tail == 0), "spectral tail")
        if r:
            b = transpose([delta[j] for j in order[:r]])
            a = [[Q(k == j) for k in range(d)] for j in order[:r]]
            fitted = transpose(product(b, a))
        else:
            fitted = [[Q(0)] * d for _ in range(d)]
        residual = [minus(x, y) for x, y in zip(delta, fitted, strict=True)]
        require(rank(fitted) == r and sum(dot(x, x) for x in residual) == tail,
                "attaining rank-r factorization")
        stats["positive_minima" if r < d else "exact_full_rank"] += 1
    stats["scaling"] += 1


def power2(k):
    return Q(1 << k) if k >= 0 else Q(1, 1 << -k)


def round32(value):
    """Round an exact rational once, with ties to even. Witnesses stay normal or zero."""
    if value == 0:
        return Q(0)
    x = abs(value)
    exponent = x.numerator.bit_length() - x.denominator.bit_length()
    exponent -= x < power2(exponent)
    require(-126 <= exponent <= 127, "outside witness exponent domain")
    step = power2(exponent - 23)
    result = round(value / step) * step
    require(abs(result) < power2(128), "binary32 overflow")
    return result


def decoded(word):
    """Recover a nonzero normal value directly from the sign, exponent and fraction."""
    require(type(word) is str and len(word) == 8 and
            all(ch in "0123456789abcdef" for ch in word), "binary32 hex word")
    bits = int(word, 16)
    biased = (bits >> 23) & 255
    require(0 < biased < 255, "expected nonzero finite normal word")
    significand = (1 << 23) + (bits & 0x7fffff)
    return (-1 if bits >> 31 else 1) * significand * power2(biased - 150)


def dot32(a, b):
    total = Q(0)
    for x, y in zip(a, b, strict=True):
        total = round32(total + round32(x * y))
    return total


def check_drift(record, stats):
    require(record.keys() == set("v g c u y dm leak energy".split()), "drift fields")
    require(type(record["v"]) is list and 2 <= len(record["v"]) <= 16, "drift dimension")
    d = len(record["v"])
    require(all(type(record[k]) is list and len(record[k]) == d for k in ("g", "u", "y")),
            "drift shape")
    require(all(type(n) is int and abs(n) <= 2**24
                for n in record["v"] + record["g"] + [record["c"]]), "exact binary32 integers")
    v, g = [list(map(Q, record[k])) for k in ("v", "g")]
    c = Q(record["c"])
    require(c == norm(v) > 0, "drift norm")
    exact_dm, exact_y = split(v, c, g)
    require(dot(exact_y, v) == dot(g, g) - exact_dm**2 - dot(exact_y, exact_y) == 0,
            "exact drift baseline")
    u, y = [list(map(decoded, record[k])) for k in ("u", "y")]
    dm, leak, energy = (decoded(record[k]) for k in ("dm", "leak", "energy"))
    require(u == [round32(a / c) for a in v], "normalized binary32 words")
    require(0 < abs(dot(u, u) - 1) < power2(-23), "near-unit direction")
    proj = [[round32(int(i == j) - round32(x * z)) for j, z in enumerate(u)]
            for i, x in enumerate(u)]
    require(y == [dot32(row, g) for row in proj] and dm == dot32(u, g), "rounded gradient")
    require(dot32(y, v) == leak != 0, "rounded radial leakage")
    energy32 = round32(round32(dot32(g, g) - round32(dm * dm)) - dot32(y, y))
    require(energy32 == energy != 0, "rounded energy defect")
    require(dot(y, v) != 0 and dot(g, g) - dm**2 - dot(y, y) != 0, "decoded drift")
    stats["drift"] += 1
    stats["words"] += 2 * d + 3
    stats["drift_radial"] += (g == v)


CHECKS = {"drift": check_drift, "geometry": check_geometry, "scaling": check_scaling}


def canonical(line):
    record = json.loads(line)
    require(type(record) is dict and
            json.dumps(record, sort_keys=True, separators=(",", ":")).encode() == line,
            "noncanonical JSON or duplicate key")
    return record


def certificates():
    paths = [ROOT / "data" / (name + ".jsonl") for name in sorted(CHECKS)]
    require(set(paths) == set((ROOT / "data").iterdir()), "unexpected dataset contents")
    payloads = {path: path.read_bytes() for path in paths}
    sums = "".join(f"{sha256(data).hexdigest()}  data/{path.name}\n"
                   for path, data in payloads.items())
    require((ROOT / "SHA256SUMS").read_bytes() == sums.encode(), "SHA256SUMS mismatch")
    for path, data in payloads.items():
        require(data.endswith(b"\n"), "missing final newline")
        for number, line in enumerate(data[:-1].split(b"\n"), 1):
            yield path.stem, number, canonical(line)


def reject(function, *args):
    try:
        function(*args)
    except Invalid:
        return
    raise Invalid(f"corruption accepted by {function.__name__}")


def corrupt(value):
    if type(value) is int:
        return value + 1
    return str(scalar(value) + Q(1, 101))


def mutations(kind, record):
    """Bypass hashes and corrupt the decoded claims at their point of use."""
    count = 0
    for key, value in record.items():
        word = kind == "drift" and key in ("u", "y", "dm", "leak", "energy")
        exhaustive = (word or key == "errors") and type(value) is list
        for i in range(len(value) if exhaustive else 1):
            modified = deepcopy(record)
            parent, index = modified, key
            while type(parent[index]) is list:
                parent, index = parent[index], i
            before = parent[index]
            parent[index] = f"{int(before, 16) ^ 1:08x}" if word else corrupt(before)
            try:
                reject(CHECKS[kind], modified, Counter())
            except Invalid as error:
                raise Invalid(f"{error} at {key}[{i}]") from error
            count += 1
    return count


def edge_tests():
    faults = [(canonical, b'{"a":1,"a":1}'), (scalar, "2/4"), (scalar, "1/0"),
              (scalar, True), (norm, [Q(1), Q(1)]), (direction, [Q(0), Q(0)]),
              (decoded, "7fc00000"), (decoded, "7f800000")]
    for check, arg in faults:
        reject(check, arg)
    require(round32(1 + power2(-24)) == 1 and
            round32(-1 - 3 * power2(-24)) == -1 - power2(-22), "halfway rounding")
    require(budget(4096, 4096, 8) == (65536, 69632, 16777216, Q(1, 16)),
            "square budget")
    # Contrast a zero output magnitude with a singular pre-normalization vector.
    v = [Q(3), Q(4)]
    require(split(v, Q(0), [Q(1), Q(0)]) == (Q(3, 5), [0, 0]), "zero magnitude")
    for ratio in (Q(0), Q(-2), Q(1)):
        require(times(ratio * norm(v), direction(v)) == times(ratio, v), "signed scaling")
    # With dependent columns, changing two scales can cost only one rank.
    base = [v, times(2, v)]
    scaled = [times(2, base[0]), times(3, base[1])]
    require(rank(base) == rank([minus(y, x) for x, y in zip(base, scaled, strict=True)]) == 1,
            "dependent columns")
    return len(faults)


def main():
    stats = Counter()
    for kind, line, record in certificates():
        try:
            CHECKS[kind](record, stats)
            stats["corruptions"] += mutations(kind, record)
        except Invalid as error:
            raise Invalid(f"{kind}.jsonl line {line}: {error}") from error
    stats["edge_rejections"] = edge_tests()
    require(stats["geometry"] == stats["fractional"] == stats["singular"] == 18 and
            stats["small_rank"] >= 2 and stats["rank_max"] == 3 and
            stats["columns"] == stats["mixed_changes"] == 171 and
            stats["parallel"] == 51 and stats["tangent"] == 42 and stats["negative_m"] > 0,
            "geometry coverage")
    require(stats["scaling"] == stats["exact_full_rank"] == 8 and
            stats["positive_minima"] == 44, "spectrum coverage")
    require(stats["drift"] == 12 and stats["words"] == 144 and stats["drift_radial"] == 6,
            "drift coverage")
    require(stats["corruptions"] == 518, "mutation coverage")
    print("exact PASS", " ".join(f"{k}={stats[k]}" for k in sorted(stats)))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        sys.exit(f"verification failed: {exc}")
