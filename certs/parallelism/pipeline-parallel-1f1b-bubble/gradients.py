"""Exact pullbacks, a versioned update trace, and a binary32 reduction witness."""

from fractions import Fraction as Q
from struct import pack, unpack


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _replay(p, m, v, events):
    """Only expose an operand after its producer's interval has ended."""
    n = p * v
    free = [0] * p
    done = {}
    previous = 0
    for j, k, op, start, end in events:
        _check(0 <= j < n and 0 <= k < m and op in ("F", "B", "W"), "unknown op")
        _check(previous <= start < end and free[j % p] <= start, "bad clock")
        previous = start
        free[j % p] = end
        key = j, k, op
        _check(key not in done, "repeated op")
        if op == "F":
            deps = [(j - 1, k, "F")] if j else []
        elif op == "B":
            deps = [(j, k, "F")]
            if j + 1 < n:
                deps.append((j + 1, k, "B"))
        else:
            deps = [(j, k, "B")]
        for dep in deps:
            _check(dep in done and done[dep] <= start, "unavailable operand")
        done[key] = end
        yield j, k, op
    _check(len(done) == 3 * n * m, "incomplete trace")


def _distance(actual, expected):
    _check(len(actual) == len(expected), "gradient dimension")
    return sum((a - b) ** 2 for a, b in zip(actual, expected))


def _monolithic(p, m):
    # The round has unit slope in z. The p/(r+1) suffix multiplies w_r x/v
    # once per round. Sum x and x^2 analytically over the entire batch.
    scale = Q((p + 1) * (m + 1) * (2 * m + 1), 12 * m) - Q(m + 1, 2)
    return [Q(p, r + 1) * scale for r in range(p)]


def _gradient_record(p, m, grad):
    residual = _distance(grad, _monolithic(p, m))
    _check(residual == 0, "flushed gradient")
    return {"gradient": list(map(str, grad)), "norm2": str(residual)}


def synchronous(p, m, v, events):
    """Replay v visits to each parameter. The loss is sum (z-1)^2/2."""
    _check(p >= 2 and m >= p and v >= 1, "dimensions")
    slopes = [Q(1, p)] + [Q(r + 1, r) for r in range(1, p)]
    gains = [Q((r + 1) ** 2, p * p * v) for r in range(p)]
    grad = [Q(0)] * p
    primal = {}
    adjoint = {}
    pending = {}
    for j, k, op in _replay(p, m, v, events):
        r = j % p
        if op == "F":
            z, x = primal[j - 1, k] if j else (0, Q(k + 1, m))
            primal[j, k] = slopes[r] * z + gains[r] * x, x
        elif op == "B":
            z, x = primal[j, k]
            dz, dx = (z - 1, 0) if j + 1 == p * v else adjoint[j + 1, k]
            adjoint[j, k] = slopes[r] * dz, dx + gains[r] * dz
            pending[j, k] = dz
            if not j:
                q = Q(p + 1, 2)
                _check(adjoint[j, k] == (q * x - 1, q * (q * x - 1)), "input pullback")
        else:
            _, x = primal.pop((j, k))
            grad[r] += pending.pop((j, k)) * x / v

    return _gradient_record(p, m, grad)


def _trace(p, r, delay):
    """The probe either follows the forward wave or waits at r for d updates."""
    d = p - 1 - r
    turn = 2 * p - 1
    drain = turn + 4 * (p - 1)
    rows = []
    for k in range(p):
        for j in range(p):
            f = k + j
            b = turn + 2 * (k + p - 1 - j)
            if k == p - 1:
                if delay and j >= r:
                    f = turn + 4 * d if j == r else drain + j - r
                b = drain + p + 2 * (p - 1 - j)
            elif delay and k >= d and j <= r:
                b += 1  # Make room for F_r(probe) before B_r(d).
            rows.extend(((j, k, "F", f, f + 1), (j, k, "B", b, b + 1),
                         (j, k, "W", b + 1, b + 2)))
    return sorted(rows, key=lambda event: event[3])


def _versioned(p, r, eta, events):
    """Only r applies early steps. Backward uses the local forward version."""
    probe = p - 1
    weights = [Q(1)] * p
    totals = [Q(0)] * p
    saved = {}
    inputs = {}
    signals = {}
    versions = []
    for j, k, op in _replay(p, p, 1, events):
        if op == "F":
            saved[j, k] = weights[j]
            inputs[j, k] = 1 if not j else inputs[j - 1, k] * saved[j - 1, k]
            if j == r and k == probe:
                versions.append(weights[j])
        elif op == "B":
            if j + 1 == p:
                signals[j, k] = inputs[j, k] * saved[j, k]  # loss y^2/2
            else:
                signals[j, k] = signals[j + 1, k] * saved[j + 1, k]
            if j == r and k == probe:
                versions.append(weights[j])
        else:
            g = signals[j, k] * inputs[j, k]
            totals[j] += g
            if k < probe:
                _check(g == 1, "earlier microbatch")
                if j == r:
                    weights[j] -= eta * g
    return totals, versions


def staleness(p):
    """Prove a nonzero gap for d>0, and a zero-gap stashed control."""
    _check(p >= 2, "stage count")
    eta = Q(1, 2 * p)
    rows = []
    previous = -1
    for d in range(p):
        r = p - 1 - d
        a = 1 - d * eta
        frozen = [p] * p
        latest = 1 - (p - 1) * eta
        delayed, versions = _versioned(p, r, eta, _trace(p, r, True))
        control, stashed = _versioned(p, r, eta, _trace(p, r, False))
        _check(versions == [a, latest] and stashed == [1, latest], "version timing")
        _check(control == frozen, "stashed control")
        expected = [p - 1 + a * a] * p
        expected[r] = p - 1 + a
        _check(delayed == expected, "asynchronous pullback")
        gap = _distance(delayed, frozen)
        _check(gap == (d * eta) ** 2 + (p - 1) * (1 - a * a) ** 2, "gap identity")
        _check(gap > previous and (gap == 0) == (d == 0), "depth law")
        previous = gap
        rows.append({"stage": r, "depth": d, "weight": str(a), "norm2": str(gap),
                     "stashed_norm2": str(_distance(control, frozen))})
    return {"p": p, "eta": str(eta), "probes": rows}


def _reduce(numerators, order, expected):
    """All exact pre-round sums fit in binary64, so packing rounds only once."""
    rounded, exact, scaled = 0.0, Q(0), 0
    for k in order:
        x = Q(numerators[k], 8)
        scaled += numerators[k]
        exact += x
        rounded = unpack(">f", pack(">f", rounded + float(x)))[0]
    bits = pack(">f", rounded).hex()
    _check(bits == expected and exact == Q(scaled, 8) == Q(31, 4), "reduction")
    return {"binary32": bits, "exact": str(exact), "scaled": scaled}


def drift(gpipe_order, fifo_order):
    """A half-ulp tie in one direction is an exact step in the other."""
    numerators = [2**24] + [1] * 62 + [-2**24]
    reverse, fifo = list(gpipe_order), list(fifo_order)
    _check(fifo == list(range(64)) and reverse == fifo[::-1], "accumulation order")
    rows = {"gpipe": _reduce(numerators, reverse, "40f80000"),
            "1f1b": _reduce(numerators, fifo, "00000000")}
    return {"m": 64, "denominator": 8, "orders": rows}


def _reject(f, *args):
    try:
        f(*args)
    except ValueError:
        return
    raise ValueError("accepted damaged gradient certificate")


def mutations():
    """Exercise structural faults, a changed update time, and wrong reductions."""
    good = _trace(2, 0, False)
    record = synchronous(2, 2, 1, good)
    faults = [good[:-1], [good[0], *good], [(2, 0, "F", 0, 1), *good[1:]],
              [(0, 0, "W", 0, 1), *good[1:]], [(0, 0, "F", 0, 2), *good[1:]]]
    for rows in faults:
        _reject(synchronous, 2, 2, 1, rows)
    grad = list(map(Q, record["gradient"]))
    grad[1] -= Q(1, 2**60)
    _reject(_gradient_record, 2, 2, grad)
    _reject(drift, range(64), range(64))
    _reject(drift, range(63, -1, -1), range(63))
    terms = [2**24] + [1] * 62 + [-2**24]
    _reject(_reduce, terms, range(64), "00000001")
    terms[1] = 0  # No change in the FIFO bits, but the exact sum must change.
    _reject(_reduce, terms, range(64), "00000000")
    altered, _ = _versioned(2, 0, Q(1, 4), _trace(2, 0, True))
    _check(_distance(altered, [2, 2]) != 0, "missed early update")
    return len(faults) + 6
