"""Check the mathematical certificates without invoking or importing a producer."""

import hashlib
import itertools
import json
from fractions import Fraction as Q
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GEOMETRIES = {
    "singleton": (1, 1), "constant": (3, 2), "zero": (4, 1),
    "mixed": (5, 2), "space": (6, 3), "antipodal": (4, 1), "corners": (4, 3),
}


class Invalid(ValueError):
    """An input or a claimed result contradicts the certificate specification."""


def require(ok, what):
    if not ok:
        raise Invalid(what)


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def check_claims(row, **expected):
    """Compare exact representations as well as values (true and 1 differ)."""
    if encode(row) != encode(expected):
        for key in row.keys() | expected.keys():
            if key not in row or key not in expected or encode(row[key]) != encode(expected[key]):
                raise Invalid(f"incorrect or unexpected field {key}")
        raise Invalid("record mismatch")


def rationals(xs, n):
    require(type(xs) is list and len(xs) == n and all(type(x) is str for x in xs),
            "incorrect rational vector shape")
    try:
        parsed = tuple(map(Q, xs))
    except (ValueError, ZeroDivisionError) as exc:
        raise Invalid("invalid rational") from exc
    require(list(map(str, parsed)) == xs, "noncanonical fraction")
    return parsed


def probability(xs, n):
    p = rationals(xs, n)
    require(min(p) >= 0 and sum(p) == 1, "invalid probability vector")
    return p


def squared(x):
    return sum(a * a for a in x)


def infinity(x):
    return max(map(abs, x))


def envelope(row, context):
    case, reference_p, reference_v, mask = context
    n, d = GEOMETRIES[case]
    p = probability(row["p"], n)
    require(len(row["v"]) == n, "number of value vectors")
    v = [rationals(x, d) for x in row["v"]]
    keep = [i for i in range(n) if mask & (1 << i)]
    a = sum(p[i] for i in keep)
    b = 1 - a
    require(a > 0, "undefined renormalization")
    full, kept, evicted, shift = [], [], [], []
    for column in zip(*v):
        total = sum(x * y for x, y in zip(p, column))
        partial = sum(p[i] * column[i] for i in keep)
        # Clear the denominator before comparing the two sides.
        residual = partial - a * total
        full.append(total)
        kept.append(partial / a)
        shift.append(residual / a)
        if b:
            other = (total - partial) / b
            evicted.append(other)
            require(residual == b * (partial - a * other), "centroid identity")
        else:
            require(residual == 0, "mass-one identity")

    diam = max(max(col) - min(col) for col in zip(*v))
    diam_sq = max(squared(x - y for x, y in zip(u, w)) for u in v for w in v)
    radius, radius_sq = max(map(infinity, v)), max(map(squared, v))
    err, err_sq = infinity(shift), squared(shift)
    require(err <= b * diam <= 2 * b * radius, "infinity bound")
    require(err_sq <= b**2 * diam_sq <= 4 * b**2 * radius_sq, "squared Euclidean bound")
    check_claims(row, case=case, p=reference_p, v=reference_v, keep=keep,
                 alpha=str(a), delta=str(b), full=list(map(str, full)),
                 kept=list(map(str, kept)), evicted=list(map(str, evicted)) if b else None,
                 shift=list(map(str, shift)), error_inf=str(err), diam_inf=str(diam),
                 radius_inf=str(radius), error2_sq=str(err_sq), diam2_sq=str(diam_sq),
                 radius2_sq=str(radius_sq))
    return b > 0 and err > 0 and err == 2 * b * radius and err_sq == 4 * b * b * radius_sq


def geometry_contexts(rows):
    offset = 0
    for case, (n, d) in GEOMETRIES.items():
        require(offset < len(rows), "missing geometry")
        first = rows[offset]
        p = probability(first["p"], n)
        v = [rationals(x, d) for x in first["v"]]
        require(len(v) == n, "geometry shape")
        if case == "zero":
            require(p.count(0) == 2, "zero-probability support")
        elif case == "constant":
            require(len(set(v)) == 1, "constant vectors")
        elif case in ("antipodal", "corners"):
            require(len(set(v)) == 2 and tuple(-x for x in v[0]) in v and
                    all(abs(x) == abs(v[0][0]) > 0 for x in v[0]), "antipodes")
        elif case in ("mixed", "space"):
            require(min(p) > 0 and len(set(v)) == n and
                    any(x.denominator > 1 for u in v for x in u), "mixed rational geometry")
        # Coverage follows from support, independently of the reported keep lists.
        support = sum(1 << i for i, x in enumerate(p) if x)
        for mask in range(1, 1 << n):
            if mask & support:
                yield case, first["p"], first["v"], mask
                offset += 1
    require(offset == len(rows) == 144, "geometry coverage")


def sink(row, context):
    w, t = context
    p = probability(row["p"], t + 1)
    eps = Q(1, 1024)
    recent = set(range(t + 2 - w, t + 1))
    window = recent | {t + 1 - w}
    streaming = recent | {0}
    require(len(window) == len(streaming) == w and 0 not in window, "window budget")
    require(p[0] == Q(3, 4) and all(p[i] == eps / (t-w+1) for i in range(1, t-w+2))
            and all(p[i] == (1-p[0]-eps) / (w-1) for i in recent), "sink distribution")

    def evaluate(indices):
        mass = sum(p[i] for i in indices)
        moment = sum(p[i] if i == 0 else -p[i] for i in indices)
        return mass, moment / mass

    _, full = evaluate(range(t + 1))
    wm, wo = evaluate(window)
    sm, so = evaluate(streaming)
    we, se = abs(wo - full), abs(so - full)
    require(wm <= 1 - p[0] < Q(1, 2) and sm >= 1 - eps, "sink mass")
    require(wo == -1 and we == Q(3, 2) and we > 100 * se > 0, "sink error")
    check_claims(row, w=w, t=t, p=row["p"], epsilon=str(eps), full=str(full),
                 window_mass=str(wm), sink_mass=str(sm), window_error=str(we),
                 sink_error=str(se), ratio=str(we / se))


def stationary(row, context):
    n, tied, budget = context
    weights = [n - (i - i % 2 if tied else i) for i in range(n)]
    steps = n + 1
    scores = [Q(w * steps, sum(weights)) for w in weights]
    # Maximal bit mask among equal optima retains the higher tied indices.
    candidates = {}
    for mask in range(1, 1 << n):
        if mask.bit_count() == budget:
            candidates[mask] = sum(x for i, x in enumerate(scores) if mask & (1 << i))
    optimum, best = max((x, mask) for mask, x in candidates.items())
    top = [i for i in range(n) if best & (1 << i)]
    outside = set(range(n)) - set(top)
    require(min((scores[i], i) for i in top) > max((scores[j], j) for j in outside),
            "top scores or canonical tie break")
    actual = sum(scores[i] for i in top)
    window = sum(scores[n - budget:])
    require(optimum == actual > window, "stationary optimum or window gap")
    check_claims(row, weights=weights, budget=budget, steps=steps,
                 scores=list(map(str, scores)), top=top, mass=str(actual),
                 optimum=str(optimum), gap=str(optimum - actual), window_mass=str(window),
                 window_gap=str(optimum - window), subsets=len(candidates),
                 maximizers=sum(x == optimum for x in candidates.values()))
    return len(candidates)


def online(rows, budget, pin):
    # Reconstruct only from currently resident tokens and the new arrival.
    resident = set()
    scores = [Q(0)] * len(rows)
    victims = []
    for t, weights in enumerate(rows):
        resident.add(t)
        normalizer = sum(weights[i] for i in resident)
        require(normalizer > 0, "undefined live attention")
        for i in resident:
            scores[i] += Q(weights[i], normalizer)
        before = sorted(resident)
        if len(resident) > budget:
            victim = min((i for i in resident if i != pin), key=lambda i: (scores[i], i))
            victims.append(victim)
            resident.remove(victim)
        require(len(resident) <= budget and not resident.intersection(victims),
                "budget or readmission")
    return victims, before, sorted(resident)


def moving(row, budget):
    rows = row["rows"]
    expected = [[1] * k for k in range(1, budget + 1)]
    expected.extend([32] * budget + [0] * k + [1] for k in range(2 * budget))
    require(encode(rows) == encode(expected), "growing support")
    victims, _, _ = online(rows, budget, None)
    require(victims == list(range(budget, 3 * budget)), "heavy tokens lost")
    greedy, window, optimal = [], [], []
    subsets = 0
    for t, weights in enumerate(rows[budget:], budget):
        live = set(range(t + 1)) - set(victims[:t - budget + 1])
        d = sum(weights)
        greedy.append(Q(sum(weights[i] for i in live), d))
        window.append(Q(sum(weights[-budget:]), d))
        candidates = [sum(x for i, x in enumerate(weights) if mask & (1 << i))
                      for mask in range(1 << (t + 1)) if mask.bit_count() == budget]
        optimal.append(Q(max(candidates), d))
        subsets += len(candidates)
    gap = sum(greedy) - sum(window)
    require(greedy == optimal and all(a > b for a, b in zip(greedy, window)),
            "moving oracle gap")
    check_claims(row, budget=budget, rows=rows, victims=victims,
                 greedy_mass=list(map(str, greedy)), window_mass=list(map(str, window)),
                 optimum=list(map(str, optimal)), gap=str(gap), subsets=subsets)
    return subsets


def needle(row, context):
    budget, q = context
    rows = row["rows"]
    t2 = 2 * budget + 1
    require(len(rows) == t2 + 1, "retrieval time")
    for t, weights in enumerate(rows):
        require(len(weights) == t + 1 and all(type(x) is int and x >= 0 for x in weights),
                "causal integer weights")
        if t == 0:
            require(weights == [1], "first token")
        elif t < t2:
            require(sum(weights) == 4096 and all(x == 1 for x in weights[1:t])
                    and weights[-1] == (1 if t == 1 else 2048), "dormant needle")
        else:
            require(sum(weights) == q and weights[:2] == [1, q - 1]
                    and Q(weights[1], q) > Q(9, 10), "retrieval mass")
    victims, keep, final = online(rows, budget, None)
    protected, pinned_keep, pinned_final = online(rows, budget, 1)
    require(victims[0] == 1 and 1 not in keep and 1 in pinned_keep, "lost needle")
    v = [1 if i == 1 else -1 for i in range(t2 + 1)]

    def retrieval(indices):
        mass = sum(rows[-1][i] for i in indices)
        require(mass > 0, "zero retrieval mass")
        return Q(sum(rows[-1][i] * v[i] for i in indices), mass)

    full = retrieval(range(t2 + 1))
    greedy, pinned = retrieval(final), retrieval(pinned_final)
    error, rescued = abs(greedy - full), abs(pinned - full)
    require(greedy == retrieval(keep) and pinned == retrieval(pinned_keep), "last eviction")
    require(2 - error == Q(2, q) and rescued == 0, "retrieval gap")
    check_claims(row, budget=budget, q=q, rows=rows, values=v, victims=victims,
                 pinned_victims=protected, keep=keep, pinned_keep=pinned_keep,
                 final_keep=final, final_pinned_keep=pinned_final,
                 full=str(full), greedy=str(greedy), pinned=str(pinned),
                 error=str(error), pinned_error=str(rescued))


def rounded_units(x, bits):
    # Here x is an integer multiple of 2^-12. Keep the leading significand
    # bits, rounding the discarded integer remainder to nearest, ties even.
    spacing = 1 << max(0, x.bit_length() - bits)
    quotient, remainder = divmod(x, spacing)
    up = 2 * remainder > spacing or (2 * remainder == spacing and quotient % 2)
    return (quotient + int(up)) * spacing


def rounding(row, context):
    fmt, kind = context
    bits = {"binary16": 11, "bfloat16": 8}[fmt]
    unit = 4096
    runs = row["runs"]
    count = 1 if kind == "tail" else 1 << bits
    require(len(runs) == 5, "run count")
    total, simulated = [0] * 4, [0] * 4
    for k, (steps, xs) in enumerate(runs):
        require(type(steps) is int and steps == (count if k < 4 else 1), "run length")
        masses = probability(xs, 4)
        ticks = [int(x * unit) for x in masses]
        require(sum(ticks) == unit, "non-dyadic row")
        if k < 4:
            require(ticks[k] == unit, "warmup")
        else:
            expected = [1, 0, 15, 4080] if kind == "tail" else [unit, 0, 0, 0]
            require(ticks == expected, "last increment")
        for i, tick in enumerate(ticks):
            require(rounded_units(tick, bits) == tick, "inexact addend")
            total[i] += steps * tick
            if tick:
                for _ in range(steps):
                    simulated[i] = rounded_units(simulated[i] + tick, bits)
    exact_victim = total.index(min(total))
    approx_victim = simulated.index(min(simulated))
    require(exact_victim == 1 and approx_victim == 0 and
            simulated[0] == simulated[1] < total[0], "tie-breaking drift")
    check_claims(row, format=fmt, kind=kind, runs=runs,
                 exact=[str(Q(x, unit)) for x in total],
                 rounded=[str(Q(x, unit)) for x in simulated],
                 victim=exact_victim, rounded_victim=approx_victim)
    return 4 * count + 1


def corrupt(value):
    if type(value) is list:
        return [corrupt(value[0]), *value[1:]] if value else [0]
    if type(value) is int:
        return value + 1
    if value is None:
        return ["0"]
    try:
        return str(Q(value) + Q(1, 37))
    except ValueError:
        return value + "_"


def fault_test(check, row, context):
    # Bypass file hashes. Every field of every record is changed in isolation.
    for key, value in row.items():
        try:
            check({**row, key: corrupt(value)}, context)
        except Invalid:
            continue
        raise Invalid(f"accepted mutated {check.__name__}.{key}")
    return len(row)


def read_rows(path):
    raw = path.read_bytes()
    rows = []
    for i, line in enumerate(raw.splitlines(keepends=True), 1):
        row = json.loads(line)
        require(type(row) is dict and line == (encode(row) + "\n").encode("ascii"),
                f"{path.name} line {i} is not canonical")
        rows.append(row)
    return rows, hashlib.sha256(raw).hexdigest()


def main():
    suites = {
        envelope: geometry_contexts,
        sink: lambda _: ((w, t) for w in (2, 4, 8, 16) for t in range(16*w, 16*w + 8)),
        stationary: lambda _: itertools.product((6, 8, 10), (False, True), range(1, 6)),
        moving: lambda _: (2, 3, 4),
        needle: lambda _: itertools.product((2, 4, 8), (16, 256, 65536)),
        rounding: lambda _: itertools.product(("binary16", "bfloat16"), ("tail", "saturation")),
    }
    names = sorted(f"data/{f.__name__}.jsonl" for f in suites)
    require(sorted(str(p.relative_to(ROOT)) for p in (ROOT / "data").iterdir()) == names,
            "unexpected data files")
    manifest = {}
    mutations = records = 0
    for check, make_contexts in suites.items():
        name = f"data/{check.__name__}.jsonl"
        rows, digest = read_rows(ROOT / name)
        manifest[name] = digest
        contexts = list(make_contexts(rows))
        require(len(rows) == len(contexts), f"coverage for {name}")
        results = []
        for line, (row, context) in enumerate(zip(rows, contexts), 1):
            try:
                results.append(check(row, context))
                mutations += fault_test(check, row, context)
            except (Invalid, KeyError, TypeError, IndexError) as exc:
                raise Invalid(f"{name} line {line}: {exc}") from exc
        records += len(rows)
        if check is envelope:
            witnesses = [ctx[0] for ctx, tight in zip(contexts, results) if tight]
            require(sorted(witnesses) == ["antipodal"] * 2 + ["corners"] * 2, "tightness")
            print(f"envelope={len(rows)} simultaneous_tight={len(witnesses)}")
        elif check in (stationary, moving):
            print(f"{check.__name__}={len(rows)} subsets={sum(results)} optimality_gap=0")
        elif check is rounding:
            print(f"rounding={len(rows)} additions_per_token={sum(results)}")
        else:
            print(f"{check.__name__}={len(rows)}")
    sums = "".join(f"{manifest[name]}  {name}\n" for name in names)
    require((ROOT / "SHA256SUMS").read_bytes() == sums.encode("ascii"),
            "SHA256SUMS mismatch")
    print(f"verified={records} python_mutations_rejected={mutations}")


if __name__ == "__main__":
    main()
