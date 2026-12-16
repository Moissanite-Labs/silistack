"""Inclusive, time-ordered affine scans and reproducible rounding witnesses."""

from fractions import Fraction as Q
from functools import lru_cache
from operator import add, mul
import struct


P = 998244353
LENGTHS = (*range(1, 10), 15, 16, 17, 31, 32, 33, 63, 64, 65, 127)


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _then(left, right):
    """Execute left first. As a function the result is right composed with left."""
    a, b = left
    c, d = right
    return c * a, c * b + d


def _then_mod(left, right):
    a, b = left
    c, d = right
    return c * a % P, (c * b + d) % P


def blelloch(steps, then, identity):
    if not steps:
        return []
    size = 1 << (len(steps) - 1).bit_length()
    tree = steps + [identity] * (size - len(steps))
    half = 1
    while half < size:
        for r in range(2 * half - 1, size, 2 * half):
            tree[r] = then(tree[r - half], tree[r])
        half *= 2

    tree[-1] = identity
    while half > 1:
        half //= 2
        for r in range(2 * half - 1, size, 2 * half):
            # The right subtree inherits the parent prefix followed by the left sum.
            tree[r - half], tree[r] = tree[r], then(tree[r], tree[r - half])
    return [then(prefix, step) for prefix, step in zip(tree, steps)]


def _sequential(steps):
    # Evaluate two scalar recurrences to recover the entire prefix map.
    at_zero, at_one = Q(0), Q(1)
    out = []
    for a, b in steps:
        at_zero = a * at_zero + b
        at_one = a * at_one + b
        out.append((at_one - at_zero, at_zero))
    return out


def _field(steps):
    return [tuple(q.numerator * pow(q.denominator, -1, P) % P for q in pair)
            for pair in steps]


def _mod_sequential(steps):
    gain, state = 1, 0
    out = []
    for a, b in steps:
        gain = (a * gain) % P
        state = (a * state + b) % P
        out.append((gain, state))
    return out


def _mod_blelloch(steps, then, identity):
    # Store each level separately. An unpaired child moves up unchanged.
    levels = [steps]
    while len(levels[-1]) > 1:
        row = levels[-1]
        parents = [then(row[i - 1], row[i]) for i in range(1, len(row), 2)]
        if len(row) % 2:
            parents.append(row[-1])
        levels.append(parents)

    prefixes = [identity]
    for row in reversed(levels[:-1]):
        children = []
        for i, prefix in enumerate(prefixes):
            children.append(prefix)
            if 2 * i + 1 < len(row):
                children.append(then(prefix, row[2 * i]))
        prefixes = children
    return [then(prefix, step) for prefix, step in zip(prefixes, steps)]


def _check_prefixes(steps, expected, then, identity, scan):
    _check(scan(steps, then, identity) == expected, "incorrect affine prefix")
    for step in steps:
        _check(then(identity, step) == then(step, identity) == step, "affine unit")
    for x, y, z in zip(steps, steps[1:], steps[2:]):
        _check(then(then(x, y), z) == then(x, then(y, z)), "affine associativity")


def _parenthesizations(steps, expected, then):
    @lru_cache(maxsize=None)
    def all_orders(lo, hi):
        if hi == lo + 1:
            return (steps[lo],)
        return tuple(then(left, right)
                     for mid in range(lo + 1, hi)
                     for left in all_orders(lo, mid)
                     for right in all_orders(mid, hi))

    def skew(lo, hi, mode):
        if hi == lo + 1:
            return steps[lo]
        if mode == 0:  # maximally right-associated
            mid = lo + 1
        elif mode == 1:  # peel alternate ends
            mid = lo + 1 if (hi - lo) % 2 else hi - 1
        else:
            mid = lo + 1 + (17 * lo + 7 * hi + 3) % (hi - lo - 1)
        return then(skew(lo, mid, mode), skew(mid, hi, mode))

    count = 0
    for stop, prefix in enumerate(expected, 1):
        results = (all_orders(0, stop) if stop <= 8 else
                   [skew(0, stop, mode) for mode in range(3)])
        _check(all(x == prefix for x in results), "reassociated prefix")
        count += len(results)
    return count


def _steps(length):
    out = []
    for t in range(length):
        a = Q((7 * t + 3 * length) % 12 - 6, 2 + (t + length) % 5)
        if a == 0 and t != 15:
            a = Q(7, 8)
        b = Q((t * t + 5 * t + length) % 23 - 11, 1 + (3 * t) % 7)
        out.append((a, b))
    return out


def _strings(steps):
    return [[str(a), str(b)] for a, b in steps]


def _row(steps):
    prefixes = _sequential(steps)
    return {"steps": _strings(steps), "prefixes": _strings(prefixes),
            "mod_prefixes": [list(x) for x in _field(prefixes)]}


def vectors():
    for length in LENGTHS:
        steps = _steps(length)
        residues = _field(steps)
        yield ([a for a, _ in residues], [b for _, b in residues],
               [b for _, b in _field(_sequential(steps))])


# Each pair of hexadecimal strings pins the last sequential and tree outputs.
# The fifth step exposes the balanced reduction of the first four leaves.
def _witnesses():
    for width, precision, low in ((32, 24, -149), (64, 53, -1074)):
        high, eps, tiny = Q(2) ** precision, Q(2) ** (1 - precision), Q(2) ** low
        zero = "0" * (width // 4)
        one = "3f800000" if width == 32 else "3ff0000000000000"
        near = (("b4800000", "b4000000") if width == 32 else
                ("bcc0000000000000", "bcb0000000000000"))
        large = "60800000" if width == 32 else "4410000000000000"
        yield width, "cancellation", [(1, high), (1, 0), (1, 1), (1, -high), (1, 0)], (zero, one)
        yield width, "near_unit", [(1 + eps, 0), (1 - eps, 1), (1 + eps, 1),
                                   (1 - eps, -2), (1, 0)], near
        yield width, "underflow", [(1, tiny), (1, 0), (Q(1, 2), 0), (2, 0),
                                   (1, 0)], (zero, zero[:-1] + "1")
        yield width, "unstable", [(2, 0), (2, 1), (2, 2 * high),
                                  (2, -4 * high)] + [(2, 0)] * 64, (zero, large)


def _operation(width, op, x, y):
    # Check each separate hardware operation against an exact dyadic oracle.
    # Binary32 operations via a wider intermediate must pass this check too.
    exact = op(Q(x), Q(y))
    fraction_bits, minimum = (23, -149) if width == 32 else (52, -1074)
    exponent = abs(exact.numerator).bit_length() - exact.denominator.bit_length()
    unit = Q(2) ** max(minimum, exponent - fraction_bits)
    nearest = round(exact / unit) * unit
    value = op(x, y)
    if width == 32:
        value, = struct.unpack(">f", struct.pack(">f", value))
    _check(value == nearest, "inexact rounding of binary operation")
    return value


def _drift(width, name, raw, expected, operation=_operation):
    steps = [(Q(a), Q(b)) for a, b in raw]
    exact = _sequential(steps)
    _check(blelloch(steps, _then, (Q(1), Q(0))) == exact, "exact witness scan")
    fmt = ">f" if width == 32 else ">d"

    def encode(x):
        value, = struct.unpack(fmt, struct.pack(fmt, float(x)))
        _check(value == x, "unrepresentable input")
        return value

    def advance(a, b, h):
        return operation(width, add, operation(width, mul, a, h), b)

    def combine(left, right):
        a, b = left
        c, d = right
        return operation(width, mul, c, a), advance(c, d, b)

    values = [(encode(a), encode(b)) for a, b in steps]
    state = 0.0
    sequential = []
    for a, b in values:
        state = advance(a, b, state)
        sequential.append(struct.pack(fmt, state).hex())
    parallel = [struct.pack(fmt, b).hex()
                for _, b in blelloch(values, combine, (1.0, 0.0))]
    _check((sequential[-1], parallel[-1]) == expected and expected[0] != expected[1],
           "wrong terminal witness bits")
    return {"width": width, "case": name, "steps": _strings(steps),
            "exact_final": str(exact[-1][1]), "sequential_bits": sequential,
            "blelloch_bits": parallel}


def generate():
    return {"scan.jsonl": [_row(_steps(n)) for n in LENGTHS],
            "drift.jsonl": [_drift(*args) for args in _witnesses()]}


def verify(datasets):
    rows = datasets["scan.jsonl"]
    _check(len(rows) == len(LENGTHS), "scan count")
    orders = 0
    for row, n in zip(rows, LENGTHS):
        steps = [(Q(a), Q(b)) for a, b in row["steps"]]
        _check(steps == _steps(n) and row == _row(steps), "scan data")
        exact = _sequential(steps)
        residues, reduced = _field(steps), _field(exact)
        _check(_mod_sequential(residues) == reduced, "modular projection")
        _check_prefixes(steps, exact, _then, (Q(1), Q(0)), blelloch)
        _check_prefixes(residues, reduced, _then_mod, (1, 0), _mod_blelloch)
        orders += _parenthesizations(steps, exact, _then)
        orders += _parenthesizations(residues, reduced, _then_mod)
    witnesses = [_drift(*args) for args in _witnesses()]
    _check(datasets["drift.jsonl"] == witnesses, "rounding data")
    return {"scan_cases": len(rows), "scan_prefixes": sum(LENGTHS),
            "parenthesizations": orders, "float_witnesses": len(witnesses)}


def mutations():
    """Exercise the verifier with one deliberately faulty pass at a time."""
    caught = 0

    def reject(test):
        nonlocal caught
        try:
            test()
        except ValueError:
            caught += 1
        else:
            raise ValueError("undetected scan mutation")

    def reverse_pass(algorithm, which, edges):
        def scan(steps, then, identity):
            calls = 0

            def merge(x, y):
                nonlocal calls
                phase = min(2, calls // edges)
                calls += 1
                return then(y, x) if phase == which else then(x, y)

            return algorithm(steps, merge, identity)
        return scan

    steps = _steps(17)
    exact = _sequential(steps)
    for phase in range(3):
        padded = reverse_pass(blelloch, phase, (1 << (len(steps) - 1).bit_length()) - 1)
        ragged = reverse_pass(_mod_blelloch, phase, len(steps) - 1)
        reject(lambda: _check_prefixes(steps, exact, _then, (Q(1), Q(0)), padded))
        reject(lambda: _check_prefixes(_field(steps), _field(exact), _then_mod, (1, 0), ragged))

    def flush(width, op, x, y):
        rounded = _operation(width, op, x, y)
        minimum = 2.0 ** (-126 if width == 32 else -1022)
        return 0.0 if abs(rounded) < minimum else rounded

    for args in _witnesses():
        if args[1] == "underflow":
            reject(lambda: _drift(*args, operation=flush))
    return caught
