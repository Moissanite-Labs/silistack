"""Replay reduction and synchronization counterexamples without host floats."""

from fractions import Fraction as Q
from operator import add


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _encode(value, width):
    """Return the rounded rational and bits. Witnesses need only normals and +0."""
    if not value:
        return Q(0), "0" * (width // 4)
    magnitude = abs(value)
    e = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    if Q(2) ** e > magnitude:
        e -= 1
    fraction_bits = width - 9
    unit = 1 << fraction_bits
    # round(Fraction) resolves halfway cases toward the even integer exactly.
    m = round(magnitude * unit / Q(2) ** e)
    if m == 2 * unit:
        e += 1
        m = unit
    _require(-126 <= e <= 127 and unit <= m < 2 * unit, "non-normal value")
    sign = int(value < 0)
    word = (sign << (width - 1)) | ((e + 127) << fraction_bits) | (m - unit)
    rounded = (-1) ** sign * m * Q(2) ** (e - fraction_bits)
    return rounded, f"{word:0{width // 4}x}"


def _ring(matrix, combine):
    """One coordinate per owner, with synchronous snapshots of each round."""
    n = len(matrix)
    state = [row.copy() for row in matrix]
    for step in range(n - 1):
        messages = []
        for sender in range(n):
            shard = (sender - 1 - step) % n
            messages.append(((sender + 1) % n, shard, state[sender][shard]))
        for receiver, shard, value in messages:
            state[receiver][shard] = combine(value, state[receiver][shard])
    output = [{r: state[r][r]} for r in range(n)]
    for step in range(n - 1):
        incoming = [output[r - 1][(r - 1 - step) % n] for r in range(n)]
        for r, value in enumerate(incoming):
            output[r][(r - 1 - step) % n] = value
    return output


def _halving_rounds(matrix, combine):
    n = len(matrix)
    state = [dict(enumerate(row)) for row in matrix]
    mask = n // 2
    while mask:
        state = [
            {k: combine(x, state[r ^ mask][k]) for k, x in row.items()
             if (r ^ k) & mask == 0}
            for r, row in enumerate(state)
        ]
        yield state
        mask //= 2


def _recursive(matrix, combine):
    n = len(matrix)
    state = list(_halving_rounds(matrix, combine))[-1]
    _require(all(row.keys() == {r} for r, row in enumerate(state)), "wrong owner")
    mask = 1
    while mask < n:
        state = [row | state[r ^ mask] for r, row in enumerate(state)]
        mask *= 2
    return state


def _naive(matrix, combine):
    root = matrix[0].copy()
    for row in matrix[1:]:
        for k, x in enumerate(row):
            root[k] = combine(root[k], x)
    return [dict(enumerate(root)) for _ in matrix]


def _cancellation(n, width):
    def rnd(x):
        return _encode(x, width)[0]

    def update(x):
        step = rnd(rnd(x / n) * Q(1, 2))
        return _encode(1 - step, width)[1]

    ticks = [2, 1 << 24, 1, -(1 << 24)] + ([1, 1, -1, -1] if n == 8 else [])
    gradients = [Q(t, 8) for t in ticks]
    _require(all(x == rnd(x) for x in gradients), "inexact input")
    _require(sum(map(abs, ticks)) < 2**63, "integer overflow possible")
    fixed = [[t] * n for t in ticks]
    inputs = [[g] * n for g in gradients]
    total = sum(gradients)
    methods = {"ring": _ring, "recursive": _recursive, "naive": _naive}
    totals, words = {}, {}
    mixed, fixed_bits = [], []
    for index, (name, method) in enumerate(methods.items()):
        exact = method(fixed, add)
        floating = method(inputs, lambda a, b: rnd(a + b))
        _require(all(row == floating[0] for row in floating), "inconsistent broadcast")
        _require(floating[0].keys() == set(range(n)), "incomplete broadcast")
        for row in exact:
            _require(row == dict.fromkeys(range(n), sum(ticks)), "fixed-point drift")
            _require(all(update(Q(x, 8)) == update(total) for x in row.values()),
                     "integer update mismatch")
        totals[name] = [int(8 * floating[0][k]) for k in range(n)]
        _require(all(Q(t, 8) == floating[0][k] for k, t in enumerate(totals[name])),
                 "nonintegral tick")
        words[name] = [update(floating[0][k]) for k in range(n)]
        for r in range(index, n, len(methods)):
            mixed.append((r, update(floating[r][0])))
            fixed_bits.append(update(Q(exact[r][0], 8)))
    _require(len({bits for _, bits in mixed}) == 3, "missing mixed-schedule witness")
    _require(len(set(fixed_bits)) == 1, "fixed-point replica divergence")
    return {
        "kind": "cancellation",
        "ranks": n,
        "format": "binary32" if width == 32 else "bfloat16",
        "input_ticks": ticks,
        "sum_ticks": totals,
        "updated_bits": words,
        "mixed_replica_bits_0": [bits for _, bits in sorted(mixed)],
        "fixed_replica_bits_0": fixed_bits,
    }


def _synchronization(n):
    gradients = [Q(i, 2) for i in range(1, n + 1)]
    buffers = list(_halving_rounds([[g] * n for g in gradients], add))
    full = buffers[-1][0][0] / n
    half = buffers[-2][0][0] / n
    _require(full * n == sum(gradients) and half * n == sum(gradients[::2]),
             "unexpected owner-zero buffer")
    eta = Q(1, 8)
    correct = 1 - eta * full
    wrong = 1 - eta * sum(gradients)
    _require(1 - wrong == n * (1 - correct) != 0, "missing scale obstruction")

    # Rank zero sends before committing. Its successor forwards the stale
    # payload and the owner retains the new value locally.
    replicas = [Q(1)]
    for r in range(n - 1):
        replicas.append(replicas[r])
        if r == 0:
            replicas[0] = correct
    _require(replicas[1] - replicas[0] == eta * full != 0, "no stale read")

    old = Q(-3, 4)
    b1, b2 = Q(9, 10), Q(999, 1000)
    prior_m, prior_v = (1 - b1) * old, (1 - b2) * old**2
    adam = {"prior": list(map(str, (old, prior_m, prior_v)))}
    for key, x in (("complete", full), ("half", half), ("stale", old)):
        m = b1 * prior_m + (1 - b1) * x
        v = b2 * prior_v + (1 - b2) * x**2
        adam[key] = list(map(str, (x, m, v)))
        if key != "complete":
            dm, dv = (1 - b1) * (x - full), (1 - b2) * (x**2 - full**2)
            _require(dm != 0 and dv != 0, "missing Adam state obstruction")
            adam[key + "_error"] = [str(dm), str(dv)]
    return {
        "kind": "synchronization",
        "ranks": n,
        "sgd": {
            "correct": str(correct),
            "unscaled": str(wrong),
            "unscaled_error": str(-(n - 1) * eta * full),
            "stale_gather_0": list(map(str, replicas)),
            "stale_error": str(eta * full),
        },
        "adam": adam,
    }


def _check(actual, expected):
    _require(type(actual) is type(expected), "wrong field type")
    if isinstance(expected, dict):
        _require(actual.keys() == expected.keys(), "wrong witness fields")
        for key, value in expected.items():
            _check(actual[key], value)
    elif isinstance(expected, list):
        _require(len(actual) == len(expected), "wrong witness length")
        for x, y in zip(actual, expected):
            _check(x, y)
    else:
        _require(actual == expected, f"incorrect witness, expected {expected!r}")


def _mutants(obj):
    if isinstance(obj, dict):
        for key, value in obj.items():
            for mutation in _mutants(value):
                yield {**obj, key: mutation}
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            for mutation in _mutants(value):
                yield obj[:i] + [mutation] + obj[i + 1:]
    elif isinstance(obj, int):
        yield obj ^ 1
    elif len(obj) in (4, 8) and all(c in "0123456789abcdef" for c in obj):
        yield f"{int(obj, 16) ^ 1:0{len(obj)}x}"
    else:
        yield "1" if obj != "1" else "0"


def verify(rows):
    expected = []
    for n in (4, 8):
        expected.extend((_cancellation(n, 32), _cancellation(n, 16), _synchronization(n)))
    _check(rows, expected)
    rejected = 0
    for actual, reference in zip(rows, expected):
        for damaged in _mutants(actual):
            try:
                _check(damaged, reference)
            except ValueError:
                rejected += 1
            else:
                raise ValueError("accepted mutated obstruction")
    return rejected
