"""Check Euclidean clipping and binary32 traces with rational arithmetic."""

import json
from fractions import Fraction as Q
from math import isqrt
from pathlib import Path


def check(ok, context):
    if not ok:
        raise ValueError(context)


def clip(vector, limit):
    square = sum(x*x for x in vector)
    if square <= limit**2:
        return vector
    length = Q(isqrt(square.numerator), isqrt(square.denominator))
    check(length**2 == square, "non-rational norm in fixture")
    return [x * limit / length for x in vector]


def mean(vectors):
    return [sum(column, Q()) / len(vectors) for column in zip(*vectors)]


def verify_clip(row):
    check(set(row) == {"kind", "limit", "gradients", "before", "after"}, "fields")
    limit = row["limit"]
    raw = row["gradients"]
    check(type(limit) is int and limit > 0, "limit")
    check(len(raw) in (2, 4, 8, 16) and len(raw[0]) > 0, "size")
    check(all(len(v) == len(raw[0]) and all(type(x) is int for x in v)
              for v in raw), "vectors")
    vectors = [list(map(Q, v)) for v in raw]
    before = mean([clip(v, limit) for v in vectors])
    global_mean = mean(vectors)
    after = clip(global_mean, limit)
    check(row["before"] == list(map(str, before)), "clip then reduce")
    check(row["after"] == list(map(str, after)), "reduce then clip")
    if before != after:
        return "strict"
    if (all(sum(x*x for x in v) > limit**2 for v in vectors)
            and any(global_mean) and any(
                sum(x*y for x, y in zip(v, w)) < 0 for v in vectors for w in vectors)):
        return "partial"
    return "control"


def binary32(q):
    """Round an exact rational to 24 significant bits, ties to even.

    The input domain here needs only normal finite results and zero.
    """
    if not q:
        return Q()
    exponent = abs(q.numerator).bit_length() - q.denominator.bit_length()
    if abs(q) < Q(2)**exponent:
        exponent -= 1
    step = Q(2)**(exponent - 23)
    rounded = round(q / step) * step
    check(exponent >= -126 and abs(rounded) < 2**128, "outside normal range")
    return rounded


def decode(bits):
    check(type(bits) is str and len(bits) == 8, "binary32 format")
    word = int(bits, 16)
    check(word >= 0 and f"{word:08x}" == bits, "noncanonical encoding")
    if not word:
        return Q()
    exponent = (word >> 23) & 255
    check(0 < exponent < 255, "expected normal or positive zero")
    mantissa = (1 << 23) + (word & ((1 << 23) - 1))
    return (-1 if word >> 31 else 1) * mantissa * Q(2)**(exponent - 150)


def replay(units):
    running = total = lost = Q()
    for u in units:
        value = binary32(Q(u, 10))
        running = binary32(running + value)
        increment = binary32(value + lost)
        new_total = binary32(total + increment)
        lost = binary32(increment - binary32(new_total - total))
        total = new_total
    return running, total


def verify_round(row):
    check(set(row) == {"kind", "case", "tenths", "exact", "forward",
                       "reverse", "by_size"}, "fields")
    units = row["tenths"]
    check(len(units) in (64, 128) and all(type(u) is int for u in units), "inputs")
    exact = sum(Q(u, 10) for u in units)
    check(str(exact) == row["exact"] and exact * 10 == sum(units), "fixed point")
    traces = {}
    for name, order in (("forward", units), ("reverse", units[::-1]),
                        ("by_size", sorted(units, key=abs, reverse=True))):
        traces[name] = replay(order)
        check(tuple(map(decode, row[name])) == traces[name], name)
    plain, compensated = traces["forward"]
    check(plain != exact and len({pair[0] for pair in traces.values()}) > 1,
          "missing order effect")
    case = row["case"]
    check(case in ("lost", "absorb", "cancel"), "rounding case")
    if case == "lost":
        check(compensated != exact and traces["by_size"][1] == exact,
              "missing compensation failure")
    else:
        check(compensated == exact, "compensation")
        check(units[:2] == [10**8, 1] and plain == (10**7 if case == "absorb" else 0),
              "absorption or cancellation")
    return case, len(units)


def verify(row):
    if row["kind"] == "clip":
        return verify_clip(row)
    check(row["kind"] == "round", "kind")
    return verify_round(row)


def corruptions(row):
    if row["kind"] == "clip":
        yield "limit", 0
        for field in ("before", "after"):
            first, *rest = row[field]
            yield field, [str(Q(first) + 1), *rest]
    else:
        yield "exact", str(Q(row["exact"]) - 1)
        for field in ("forward", "reverse", "by_size"):
            for i in (0, 1):
                pair = row[field].copy()
                pair[i] = f"{int(pair[i], 16) ^ 1:08x}"
                yield field, pair


def main():
    lines = (Path(__file__).parent / "data/edges.jsonl").read_bytes().splitlines()
    check(len(lines) == len(set(lines)), "duplicate edge case")
    rows = [json.loads(line) for line in lines]
    results = [verify(row) for row in rows]
    check(set(results) == {"partial", "control", "strict"} | {
        (c, n) for c in ("lost", "absorb", "cancel") for n in (64, 128)}, "coverage")
    check(binary32(10**7 + binary32(Q(1, 10))) == 10**7, "single addition")
    check(binary32(1 + Q(1, 2**24)) == 1 and
          binary32(1 + Q(3, 2**24)) == 1 + Q(1, 2**22), "rounding ties")
    mutations = 0
    for row in rows:
        for key, bad in corruptions(row):
            try:
                verify({**row, key: bad})
            except ValueError:
                mutations += 1
            else:
                raise ValueError(f"undetected edge mutation in {key}")
    print(f"edges PASS rows={len(rows)} strict_clip={results.count('strict')} "
          f"partial_equal={results.count('partial')} "
          f"binary32={sum(r['kind'] == 'round' for r in rows)} mutations={mutations}")


if __name__ == "__main__":
    main()
