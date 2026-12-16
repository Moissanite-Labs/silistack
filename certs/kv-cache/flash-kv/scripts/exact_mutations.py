"""Single-site mutations targeting the rational certificates themselves.

Every original must return a known exact value. Only a different numerical
answer kills an edit. Compilation errors and all runtime exceptions propagate.
"""

from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
from math import factorial
from pathlib import Path


def _softmax():
    unit = 1 << 256
    # Independently locate exp(-1/2) strictly inside one grid cell. Reciprocate
    # the positive series with a geometric bound on the omitted terms.
    partial = sum(Q(1, (1 << k) * factorial(k)) for k in range(101))
    tail = Q(2, (1 << 101) * factorial(101))
    floor = unit // (partial + tail)
    if unit // partial != floor:
        raise ArithmeticError("insufficient precision to locate the grid cell")
    yield "exp_bounds", (Q(-1, 2),), (Q(floor, unit), Q(floor+1, unit)), [
        ("total += term", "total -= term"),
        ("term * y / k", "term * y / (k + 1)"),
        ("-((-total * _UNIT) // 1)", "(total * _UNIT) // 1"),
    ]
    yield "exp_bounds", (-300,), (0, Q(1, unit)), [
        ("return 0, 1", "return 0, 0"),
    ]
    args = ((1, 4, 4, 0, 2), (2, -5, 1, 3, 7), (1, 2, 2))
    terms = {-3: (1, 2), 0: (2, -4), -4: (1, 3), -2: (1, 7)}
    yield "formal", args, (4, terms), [
        ("e + (pivot - merged)", "e - (pivot - merged)"),
        ("(scores[i] - local) + (local - merged)", "(scores[i] - local)"),
        ("moment + values[i]", "moment - values[i]"),
    ]
    # The smaller mass lies in [0, 1/unit]. A negative coefficient reverses
    # the endpoints. Exercise both directions of the pivot change.
    interval = (Q(2*unit - 3, unit + 1), 2)
    yield "online", ((-300, 0), (-3, 2), 1), interval, [
        ("_shift(state, pivot - merged)", "_shift(state, 0)"),
        ("low if c >= 0 else high", "low"),
        ("high if d >= 0 else low", "high"),
    ]
    yield "online", ((0, -300), (2, -3), 1), interval, [
        ("_shift((a, b, c, d), local - merged)", "_shift((a, b, c, d), 0)"),
        ("b if c >= 0 else a", "a"),
    ]
    yield "reference", ((-300, 0, -300), (-3, 2, -1)), (Q(2*unit - 4, unit + 2), 2), [
        ("mass_hi += count * hi", "mass_hi += hi"),
        ("moment_lo += min(a, b)", "moment_lo += max(a, b)"),
    ]
    yield "error_bound", (3, 2, Q(1, 4), Q(1, 8)), Q(5, 22), [
        ("mass_floor - mass_error", "mass_floor + mass_error"),
    ]


def _geometry():
    r = Q(3, 5), Q(4, 5)
    yield "cayley", (2, 1), r, [
        ("a*a - b*b", "a*a + b*b"),
        ("2*a*b / den", "a*b / den"),
    ]
    yield "phase", (r, -3), (Q(-117, 125), Q(-44, 125)), [
        ("-s if t < 0 else s", "s"),
        ("compose(base, base)", "base"),
    ]
    yield "rope", ((1, 2, -1, 3), (r, (0, 1)), 1), (-1, 2, -3, -1), [
        ("c*p - u*v", "c*p + u*v"),
        ("u*p + c*v", "u*p - c*v"),
    ]
    yield "hd", ((1, 2, 3, 4), (1, -1, 1, 1)), (6, 2, -8, 4), [
        ("(j, s*v)", "(j, v)"),
        ("(i & j).bit_count()", "(i | j).bit_count()"),
    ]
    yield "coherence", ((3, -4, 0, 0),), Q(64, 25), [
        ("max(map(abs, x))", "max(x)"),
    ]
    yield "tail_bound", (8, 8, 3), Q(15, 64), [
        ("range(1, 2*r, 2)", "range(1, 2*r - 1, 2)"),
    ]
    yield "quantize", ((14, -1, 3, 0), 4), (14, -2, 4, 0), [
        ("peak / qmax", "peak / (qmax + 1)"),
        ("+ F(1, 2)", "+ F(0)"),
        ("-magnitude if v < 0 else magnitude", "magnitude"),
    ]
    expected = dict(error_sq=1, error_sq_bound=Q(49, 4), dot_error=2,
                    dot_abs_bound=7, energy_error=-1, energy_abs_bound=Q(77, 4))
    yield "envelope", ((7, 1), (1, -2), 2), expected, [
        ("map(abs, q)", "map(abs, x)"),
        ("energy_bound = 2 *", "energy_bound = 1 *"),
    ]


def run():
    """Require distinct, executable edits and an exact numerical mismatch each."""
    root = Path(__file__).resolve().parents[1] / "flashkv"
    counts = Counter()
    seen = set()
    digest = sha256()
    for name, suite in (("softmax", _softmax), ("geometry", _geometry)):
        path = root / (name + ".py")
        source = path.read_text()
        original = {}
        exec(compile(source, str(path), "exec"), original)
        for fn, args, expected, edits in suite():
            if original[fn](*args) != expected:
                raise ArithmeticError(f"unmodified {name}.{fn} failed its control")
            for old, new in edits:
                if source.count(old) != 1 or old == new:
                    raise ValueError((fn, old, new))
                candidate = source.replace(old, new)
                key = sha256(candidate.encode()).digest()
                if key in seen:
                    raise ValueError("duplicate edit")
                seen.add(key)
                namespace = {}
                exec(compile(candidate, "<mutant>", "exec"), namespace)
                if namespace[fn](*args) == expected:
                    raise ArithmeticError(("survived", fn, old, new))
                counts[name] += 1
                digest.update(f"{name}.{fn} | {old} | {new}\n".encode())
    return {"distinct": len(seen), "killed": sum(counts.values()),
            "families": dict(counts), "edits_sha256": digest.hexdigest()}


if __name__ == "__main__":
    import json

    print(json.dumps(run(), sort_keys=True))
