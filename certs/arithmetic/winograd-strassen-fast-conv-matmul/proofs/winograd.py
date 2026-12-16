"""Exact Cook–Toom certificates for valid filtering with an unflipped kernel."""

from fractions import Fraction
from itertools import product
from math import prod


def _nodes(n):
    """Take n−1 finite points in the order 0, 1, −1, 2, −2, …"""
    return [(-1)**(j + 1) * ((j + 1) // 2) for j in range(n - 1)] + ["infinity"]


def _evaluation(nodes, width):
    """Evaluation at infinity extracts the leading coefficient at this width."""
    finite = [[x**j for j in range(width)] for x in nodes[:-1]]
    return finite + [[0] * (width - 1) + [1]]


def _polynomial(roots):
    """Ascending coefficients of the monic polynomial with the given roots."""
    coefficients = [1]
    for x in roots:
        coefficients = [a - x*b for a, b in zip([0] + coefficients, coefficients + [0])]
    return coefficients


def factors(m, r=3):
    """Return AT, G, BT for arbitrary positive output and filter lengths.

    For each finite point x, put the numerator of the Lagrange polynomial
    in BT and its reciprocal denominator in G. The full monic polynomial
    carries the leading coefficient. Transposing interpolation gives the
    filtering tensor because the coefficient of X^(i+j) pairs with d[i+j].
    """
    if type(m) is not int or type(r) is not int or min(m, r) < 1:
        raise ValueError("output and filter lengths must be positive integers")
    nodes = _nodes(m + r - 1)
    at = [list(column) for column in zip(*_evaluation(nodes, m))]
    g = _evaluation(nodes, r)
    bt = []
    for i, x in enumerate(nodes[:-1]):
        others = [y for y in nodes[:-1] if y != x]
        denominator = prod(x - y for y in others)
        g[i] = [Fraction(coefficient, denominator) for coefficient in g[i]]
        bt.append(_polynomial(others) + [0])
    bt.append(_polynomial(nodes[:-1]))
    return at, g, bt


def _require(valid, message):
    if not valid:
        raise ValueError(message)


def _norm(matrix):
    return max(sum(map(abs, row)) for row in matrix)


def _largest(matrix):
    return max(max(map(abs, row)) for row in matrix)


def _inverse_pair(nodes, g, bt):
    """V B D = I, where D contains the reciprocal Lagrange denominators."""
    n = len(nodes)
    v = _evaluation(nodes, n)
    diagonal = [row[0] for row in g[:-1]] + [1]

    def scaled_transpose(matrix):
        return [[x * scale for x, scale in zip(row, diagonal)] for row in zip(*matrix)]

    return v, scaled_transpose(bt), scaled_transpose(v)


def _conditioning(bt, v, inverse_v, inverse_bt):
    return {
        "max_entry": _largest(v),
        "condition": _norm(v) * _norm(inverse_v),
        "input_max_entry": _largest(bt),
        "input_condition": _norm(bt) * _norm(inverse_bt),
    }


def _dimension(m, r, d):
    """Select an identity minor of the unfolding along the input mode."""
    n = m + r - 1
    rows = []
    for position in product(range(n), repeat=d):
        output, kernel = 0, 0
        for k in position:
            i = min(k, m - 1)
            output = output*m + i
            kernel = kernel*r + (k - i)
        rows.append([output, kernel])
    return {
        "dimension": d,
        "minor": rows,
        "minimum": n**d,
        "direct": (m*r)**d,
        "gain": Fraction(m*r, n)**d,
        "coefficients": (m*r*n)**d,
    }


def generate():
    tiles = []
    for m in (2, 4, 6):
        r = 3
        at, g, bt = factors(m, r)
        nodes = _nodes(m + r - 1)
        tiles.append({
            "m": m, "r": r, "nodes": nodes, "AT": at, "G": g, "BT": bt,
            "dimensions": [_dimension(m, r, d) for d in (1, 2)],
            **_conditioning(bt, *_inverse_pair(nodes, g, bt)),
        })
    return {"tiles": tiles}


def _check_matrix(matrix, height, width):
    _require(type(matrix) is list and len(matrix) == height, "wrong row count")
    for row in matrix:
        _require(type(row) is list and len(row) == width, "wrong column count")
        _require(all(type(x) in (int, Fraction) for x in row), "non-rational entry")


def _check_inverse(matrix, inverse):
    for i, row in enumerate(matrix):
        for j, column in enumerate(zip(*inverse)):
            value = sum(x*y for x, y in zip(row, column))
            _require(value == int(i == j), "failed inverse identity")


def _check_dimension(record, d, m, r, coefficients):
    n = m + r - 1
    _require(record["dimension"] == d, "wrong dimension")
    # Each axis contributes an independent sum over the transform index.
    # Distributing gives the whole d-dimensional coefficient, even for a
    # non-separable input or filter. Check every coefficient, including zeros.
    count = 0
    for axes in product(coefficients, repeat=d):
        coefficient = prod(coefficients[axis] for axis in axes)
        expected = int(all(i + j == k for i, j, k in axes))
        _require(coefficient == expected, "filtering tensor mismatch")
        count += 1
    _require(count == record["coefficients"] == (m*r*n)**d, "wrong coefficient count")

    # A bilinear product contributes an outer product to this unfolding.
    # The displayed identity minor therefore requires at least n**d products.
    outputs = list(product(range(m), repeat=d))
    kernels = list(product(range(r), repeat=d))
    inputs = list(product(range(n), repeat=d))
    _check_matrix(record["minor"], len(inputs), 2)
    for p, (a, b) in enumerate(record["minor"]):
        _require(type(a) is int and 0 <= a < len(outputs), "invalid output index")
        _require(type(b) is int and 0 <= b < len(kernels), "invalid kernel index")
        for q, position in enumerate(inputs):
            axes = zip(outputs[a], kernels[b], position)
            entry = prod(coefficients[axis] for axis in axes)
            _require(entry == int(p == q), "minor is not the identity")
    _require(record["minimum"] == len(inputs), "incorrect rank bound")
    _require(record["direct"] == len(outputs)*len(kernels), "incorrect direct cost")
    _require(record["gain"] == Fraction(len(outputs)*len(kernels), len(inputs)),
             "incorrect product ratio")


def _check_tile(tile, m):
    r, n = 3, m + 2
    _require((tile["m"], tile["r"]) == (m, r), "wrong tile")
    nodes = tile["nodes"]
    _require(nodes == _nodes(n) and all(type(x) is int for x in nodes[:-1]),
             "wrong interpolation points")
    at, g, bt = tile["AT"], tile["G"], tile["BT"]
    _check_matrix(at, m, n)
    _check_matrix(g, n, r)
    _check_matrix(bt, n, n)

    # Check the evaluation maps and the actual inverses used in the norms.
    _require(list(map(list, zip(*at))) == _evaluation(nodes, m), "wrong output map")
    for row in bt[:-1]:
        _require(row[-2:] == [1, 0], "wrong monic input polynomial")
    for a, powers in zip(g[:-1], _evaluation(nodes, r)[:-1]):
        _require(a == [a[0]*x for x in powers], "wrong filter evaluation")
    _require(g[-1] == [0, 0, 1], "wrong leading filter coefficient")
    v, inverse_v, inverse_bt = _inverse_pair(nodes, g, bt)
    _check_inverse(v, inverse_v)
    _check_inverse(bt, inverse_bt)
    for key, value in _conditioning(bt, v, inverse_v, inverse_bt).items():
        _require(tile[key] == value, "wrong transform statistic " + key)
    # At m=2q the extreme node is q, and V^(-1)[0,0]=1 by evaluation at 0.
    # Hence the infinity-norm condition number is at least q^(m+1).
    q = m // 2
    _require(inverse_v[0][0] == 1 and tile["max_entry"] == q**(n - 1),
             "Vandermonde growth witness failed")
    _require(tile["condition"] >= q**(n - 1), "Vandermonde bound failed")
    # The coefficient of X in X times the product of (X²−j²) has magnitude (q!)².
    _require(abs(bt[-1][1]) == prod(range(1, q + 1))**2, "input growth witness failed")

    coefficients = {
        (i, j, k): sum(at[i][s] * g[s][j] * bt[s][k] for s in range(n))
        for i, j, k in product(range(m), range(r), range(n))
    }
    _require(len(tile["dimensions"]) == 2, "missing dimension")
    for d, record in enumerate(tile["dimensions"], 1):
        _check_dimension(record, d, m, r, coefficients)


def verify(cert):
    """Check the submitted factors and rank witnesses without regenerating them."""
    try:
        tiles = cert["tiles"]
        _require(len(tiles) == 3, "missing tile")
        for m, tile in zip((2, 4, 6), tiles):
            _check_tile(tile, m)
        for key in ("max_entry", "condition", "input_max_entry", "input_condition"):
            _require(tiles[0][key] < tiles[1][key] < tiles[2][key],
                     "expected growth in " + key)
    except (TypeError, KeyError, IndexError) as exc:
        raise ValueError("malformed filtering certificate") from exc
