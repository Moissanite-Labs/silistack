"""Exact attention traces and counterexamples to reuse outside the causal contract."""

from fractions import Fraction as F
import struct


def _need(test, message):
    if not test:
        raise ValueError(message)


def _dense(tokens, mask):
    """Materialise each normalised attention row directly from dot products."""
    h = [(F(t + 1, 2), F(1 + t * t % 13, 3)) for t in tokens]
    trace = [h]
    for _ in range(3):
        queries = [((2*a + b)/3, (a + 2*b)/3) for a, b in h]
        keys = [((a + b)/2, (a + 3*b)/4) for a, b in h]
        values = [((3*a + b)/4, (a + 2*b)/3) for a, b in h]
        updated = []
        for i, (u, v) in enumerate(queries):
            lo = max(i - 2, 0) if mask == "window" else 0
            hi = len(h) if mask == "full" else i + 1
            scores = [1 + u*k + v*l for k, l in keys[lo:hi]]
            z = sum(scores)
            row = [s / z for s in scores]
            _need(min(row) > 0 and sum(row) == 1, "attention measure")
            updated.append(tuple(h[i][c] + sum(w * values[lo+j][c]
                                                for j, w in enumerate(row))
                                 for c in (0, 1)))
        h = updated
        trace.extend([keys, values, h])
    return trace


def _moments(tokens, mask):
    """Recompute with feature sums, separately deriving all projections.

    The three features are 1, k[0], k[1]. Each accumulates a mass
    and two weighted values. In the window case subtract expired terms.
    """
    state = [(F(n, 2) + F(1, 2), F((n**2 % 13) + 1, 3)) for n in tokens]
    result = [state]
    for _ in range(3):
        keys, values, products = [], [], []
        for x, y in state:
            k = ((x+y)*F(1, 2), y + (x-y)*F(1, 4))
            v = (x + (y-x)*F(1, 4), y + (x-y)*F(1, 3))
            keys.append(k)
            values.append(v)
            products.append([a*b for a in (1, *k) for b in (1, *v)])

        if mask == "full":
            sums = [sum(col) for col in zip(*products)]
        else:
            sums = [0] * 9
        output = []
        for i, (x, y) in enumerate(state):
            if mask != "full":
                for j in range(9):
                    sums[j] += products[i][j]
                    if mask == "window" and i >= 3:
                        sums[j] -= products[i-3][j]
            # Multiply the entire query feature vector by three.
            mass, sx, sy = (3*sums[j] + (x+x+y)*sums[j+3] + (x+y+y)*sums[j+6]
                            for j in range(3))
            _need(mass > 0, "nonpositive denominator")
            output.append((x + sx/mass, y + sy/mass))
        state = output
        result.extend((keys, values, output))
    return result


def _causal(p, left, right, evaluate):
    """The ten matrices are H0, K0, V0, H1, K1, V1, H2, K2, V2, H3."""
    for part in (p, left, right):
        _need(type(part) is list and len(part) <= 10 and
              all(type(t) is int and 0 <= t < 256 for t in part), "token list")
    _need(left != right, "equal suffixes")
    baseline = evaluate(p, "causal")
    for suffix in (left, right):
        trace = evaluate(p + suffix, "causal")
        _need([rows[:len(p)] for rows in trace] == baseline, "prefix mismatch")
    return dict(kind="causal", prefix=p, left=left, right=right,
                trace=[[[str(a), str(b)] for a, b in rows] for rows in baseline])


def _obstruction(d, evaluate):
    """d=0 changes a suffix under a full mask. d>0 changes prior context."""
    if d:
        mask = "window"
        x, y = ([t] + [2]*(d-1) + [1, 2, 3, 4, 5] for t in (0, 1))
        block = slice(d, None)
    else:
        mask = "full"
        x, y = [0, 0, 0, 0], [0, 0, 0, 1]
        block = slice(0, 3)
    a, b = evaluate(x, mask), evaluate(y, mask)
    errors = {}
    for layer in range(3):
        for name, idx in (("K", 1), ("V", 2)):
            pairs = zip(a[3*layer+idx][block], b[3*layer+idx][block])
            distances = [sum((u-v)**2 for u, v in zip(l, r)) for l, r in pairs]
            for i, value in enumerate(distances):
                reached = d + i <= 2*layer if d else layer > 0
                _need((value > 0) == reached, "unexpected dependency boundary")
            errors[name + str(layer)] = dict(
                affected=[i for i, v in enumerate(distances) if v],
                norm_squared=str(sum(distances)))
    return dict(kind=mask, x=x, y=y, distance=d, errors=errors)


def _rotate(point, n):
    a, b = point
    s = F(4 if n > 0 else -4, 5)
    c = F(3, 5)
    for _ in range(abs(n)):
        a, b = c*a - s*b, s*a + c*b
    return a, b


def _rotary(delta):
    # The query lies one position after its key, both before and after the move.
    old = _rotate((1, 0), 8)
    key = _rotate((1, 0), 8 + delta)
    query = _rotate((F(3, 5), F(-4, 5)), 9 + delta)
    repaired = _rotate(old, delta)
    _need(repaired == key == query, "phase correction")
    error = sum((u-v)**2 for u, v in zip(key, old))
    stale = sum(u*v for u, v in zip(query, old))
    score = sum(u*v for u, v in zip(query, repaired))
    _need(stale < score == 1 and error > 0, "phase drift")
    return dict(kind="rotary", delta=delta, stale=str(stale), repaired=str(score),
                key_error_squared=str(error))


def _phase_check(delta):
    # P_n(2 cos t) = 2 cos(nt), evaluated independently of the rotation.
    prev, now = 2, F(6, 5)
    for _ in range(abs(delta)):
        prev, now = now, F(6, 5)*now - prev
    _need(prev < 2, "rotary period")
    return dict(kind="rotary", delta=delta, stale=str(prev/2), repaired="1",
                key_error_squared=str(2-prev))


def _single(value):
    return struct.unpack(">f", struct.pack(">f", value))[0]


def _project(row, scale, rounded, tiled):
    """Products and every add round separately when rounded is _single."""
    a, b, c, d = (rounded(x*w) for x, w in zip(row, (scale, scale, -scale, scale)))
    if tiled:
        return rounded(rounded(a+c) + rounded(b+d))
    return rounded(rounded(rounded(a+b) + c) + d)


def _drift(cancel):
    # At index zero causal attention has A[0,0]=1, so its output is V[0].
    row = (1, F(1, 2**24), cancel, F(1, 2**24))
    fields = {}
    for name, scale in (("K", 1), ("V", 2)):
        exact = _project(row, scale, F, True)
        _need(exact == _project(row, scale, F, False), "rational drift")
        batch = [_project(r, scale, _single, True) for r in (row, (2, 1, 0, 2))]
        recomputed = _project(row, scale, _single, False)
        _need(batch[0] != recomputed, "missing float drift")
        fields[name] = dict(exact=str(exact), cached=struct.pack(">f", batch[0]).hex(),
                            single=struct.pack(">f", recomputed).hex())
    return dict(kind="binary32", cancel=cancel, **fields)


def _drift_check(cancel):
    # In units of 2^-24, the first add is 2^24+1, exactly halfway.
    # Round-to-nearest-even drops that unit. Without cancellation
    # the final add ties again. The tiled sum retains both small terms.
    fields = {}
    for name, scale in (("K", 1), ("V", 2)):
        base = (1-cancel) << 24
        exact = scale * (base+2)
        single = scale * (base+cancel)

        def bits(units):
            high = units.bit_length() - 1
            significand = (units << 23) >> high
            _need((significand << high) == (units << 23), "inexact significand")
            word = ((high - 24 + 127) << 23) | (significand - (1 << 23))
            return f"{word:08x}"

        fields[name] = dict(exact=str(F(exact, 1 << 24)),
                            cached=bits(exact), single=bits(single))
    return dict(kind="binary32", cancel=cancel, **fields)


def records():
    """Return a deterministic set of witnesses, including empty boundaries."""
    for n in range(9):
        prefix = [(i*i + 7*n + 1) % 19 for i in range(n)]
        yield _causal(prefix, [0, 7][:n % 3], [255, n, 4][:1 + n % 3], _dense)
    yield _causal([0]*4, [0], [1], _dense)
    for distance in range(6):
        yield _obstruction(distance, _dense)
    for delta in (-8, -3, -1, 1, 2, 7):
        yield _rotary(delta)
    for cancel in (0, 1):
        yield _drift(cancel)


def _same(a, b):
    if type(a) is not type(b):
        return False
    if type(a) is dict:
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in b)
    if type(a) is list:
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def _check_trace(record):
    _need(set(record) == {"kind", "prefix", "left", "right", "trace"}, "trace fields")
    for name in ("prefix", "left", "right"):
        part = record[name]
        _need(type(part) is list and len(part) <= 10, "witness length")
        for token in part:
            _need(type(token) is int and token in range(256), "witness token")
    _need(record["left"] != record["right"], "unchanged suffix")
    n = len(record["prefix"])
    proof = record["trace"]
    _need(type(proof) is list and len(proof) == 10, "trace depth")
    # Check each stored coefficient against both independent continuations.
    for name in ("left", "right"):
        computed = _moments(record["prefix"] + record[name], "causal")
        for i in range(10):
            rows = proof[i]
            _need(type(rows) is list and len(rows) == n, "matrix shape")
            for j in range(n):
                _need(_same(rows[j], list(map(str, computed[i][j]))), "trace value")


def _check_obstruction(record):
    fields = {"kind", "x", "y", "distance", "errors"}
    _need(set(record) == fields, "obstruction fields")
    d = record["distance"]
    x, y = record["x"], record["y"]
    for tokens in (x, y):
        _need(type(tokens) is list and all(type(t) is int for t in tokens), "tokens")
    _need(type(d) is int, "distance type")
    if record["kind"] == "full":
        _need(d == 0 and x == [0]*4 and y == [0]*3 + [1], "suffix change")
        size = 3
    else:
        size = 5
        _need(1 <= d <= size and len(x) == len(y) == d+size, "window dimensions")
        _need(x[0] == 0 and y[0] == 1 and x[1:] == y[1:], "left boundary")
        _need(x[1:d] == [2]*(d-1) and x[d:] == list(range(1, size+1)), "block tokens")

    first, second = (_moments(t, record["kind"]) for t in (x, y))
    expected = {}
    for name, index in zip(("K0", "V0", "K1", "V1", "K2", "V2"), (1, 2, 4, 5, 7, 8)):
        layer = int(name[1])
        width = max(0, 2*layer+1-d) if d else (size if layer else 0)
        changed = []
        square = F(0)
        for i in range(size):
            u, v = first[index][d+i], second[index][d+i]
            if u != v:
                changed.append(i)
            # Polarisation gives a separate check of the squared distance.
            square += sum(a*a + b*b - 2*a*b for a, b in zip(u, v))
        _need(changed == list(range(width)), "dependency radius")
        expected[name] = {"affected": changed, "norm_squared": str(square)}
    _need(_same(record["errors"], expected), "distortion certificate")


def verify(record):
    """Replay a certificate using independent numerical calculations."""
    _need(type(record) is dict, "record type")
    kind = record.get("kind")
    if kind == "causal":
        return _check_trace(record)
    if kind in ("full", "window"):
        return _check_obstruction(record)
    if kind == "rotary":
        delta = record.get("delta")
        _need(type(delta) is int and -8 <= delta <= 8 and delta, "position offset")
        reference = _phase_check(delta)
    elif kind == "binary32":
        cancel = record.get("cancel")
        _need(type(cancel) is int and cancel in (0, 1), "projection case")
        reference = _drift_check(cancel)
    else:
        raise ValueError("unknown attention certificate")
    _need(_same(record, reference), "inconsistent attention certificate")


def mutations():
    """Require rejection of corrupted traces, boundaries and arithmetic."""
    from copy import deepcopy

    def reject(function, *args):
        try:
            function(*args)
        except ValueError:
            return 1
        raise ValueError("undetected attention mutation")

    def leak(tokens, _mask):
        return _dense(tokens, "full")

    def forget(tokens, _mask):
        return _dense(tokens, "causal")

    count = reject(_causal, [0]*3, [0], [1], leak)
    count += reject(_obstruction, 0, forget)
    count += reject(_obstruction, 5, forget)
    row = _causal([0, 1], [1], [], _dense)
    for slot in range(10):
        bad = deepcopy(row)
        bad["trace"][slot][1][0] = "0"
        count += reject(verify, bad)
    count += reject(verify, dict(row, prefix=[False, 1]))
    count += reject(verify, dict(row, right=[1]))
    count += reject(verify, dict(row, extra=0))
    for distance in range(6):
        bad = _obstruction(distance, _dense)
        bad["errors"]["K2"]["norm_squared"] = "0" if distance < 5 else "1"
        count += reject(verify, bad)
        bad = _obstruction(distance, _dense)
        bad["errors"]["V1"]["affected"].append(4)
        count += reject(verify, bad)
    phase = _rotary(-1)
    for name in ("stale", "repaired", "key_error_squared", "delta"):
        count += reject(verify, dict(phase, **{name: 0 if name == "delta" else "0"}))
    for cancel in (0, 1):
        for field in ("K", "V"):
            drift = _drift(cancel)
            drift[field]["cached"] = drift[field]["single"]
            count += reject(verify, drift)
    return count
