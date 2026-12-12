"""Check cost certificates by counting waves, bytes and reduction levels."""

import json
from fractions import Fraction as Q
from itertools import product, zip_longest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "data" / "geometry.jsonl"
LENGTHS = (1024, 4096, 16384, 65536, 131072)
FIELDS = {
    "shape", "saturation", "utilization", "kv_per_token", "buffer",
    "reduction", "critical", "first_below", "break_even", "levels", "speedup",
}


class Invalid(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise Invalid(message)


def rational(value):
    f = Q(value)
    require(str(f) == value, "noncanonical fraction")
    return f


def coverage(work, capacity):
    return Q(1) if work >= capacity else Q(work, capacity)


def check(row, shape):
    require(row.keys() == FIELDS and row["shape"] == list(shape), "shape or fields")
    require(all(type(x) is int for x in row["shape"]), "nonintegral axes")
    for key in ("saturation", "kv_per_token", "buffer", "reduction", "first_below", "levels"):
        require(type(row[key]) is int, key)
    sm, batch, heads, group, splits, width = shape
    queries = batch * heads
    threshold = row["saturation"]
    require((threshold - 1) * queries < sm <= threshold * queries, "saturation boundary")
    u = rational(row["utilization"])
    u1 = coverage(queries, sm)
    require(u == coverage(queries * splits, sm), "active SMs")
    require((u == 1) == (splits >= threshold) and u1 <= u, "saturation equivalence")
    if batch == 1:
        require(u1 == Q(heads, sm) and coverage(heads * threshold, sm) == 1, "decode")

    # Simulate a level at a time, retaining a lone child if needed.
    nodes = splits
    levels = merges = 0
    while nodes > 1:
        merges += nodes // 2
        nodes -= nodes // 2
        levels += 1
    require(levels == row["levels"] and merges == splits - 1, "reduction tree")

    keys = 2 * width * batch * (heads // group)
    per_token = keys + keys
    require(row["kv_per_token"] == per_token, "KV bytes")
    outputs = queries * splits * width * 4
    statistics = queries * splits * 2 * 4
    buffer = row["buffer"]
    require(buffer == outputs + statistics, "partial scratch")
    delta = row["reduction"]
    require(delta == buffer + buffer, "write and read")
    cutoff = rational(row["critical"])
    require(cutoff * per_token / 20 == delta, "5% equality")
    first = row["first_below"]
    require((first - 1) * per_token <= 20 * delta < first * per_token, "strict crossover")

    # Solve for equal time by replaying the two stages in units of full-SM bytes.
    def time_saved(n):
        kv = per_token * n
        return kv / u1 - (kv / u + delta / u1)

    if u1 == u:
        require(row["break_even"] is None and time_saved(1) < 0, "no crossing")
        win = None
    else:
        tied = rational(row["break_even"])
        require(tied > 0 and time_saved(tied) == 0, "speed equality")
        win = int(tied) + 1
        require(time_saved(win - 1) <= 0 < time_saved(win), "first faster length")

    require(len(row["speedup"]) == len(LENGTHS), "length coverage")
    faster = smaller = under = 0
    for n, speed in zip(LENGTHS, row["speedup"]):
        kv = batch * (heads // group) * n * width * 2 * 2
        require(kv == row["kv_per_token"] * n, "stage 1")
        overhead = Q(delta, kv)
        require((overhead < Q(1, 20)) == (n >= first), "traffic ratio")
        under += overhead < Q(1, 20)
        # Exactly one score per query and token. The partial buffer is reused.
        scores = 4 * queries * n
        require(Q(buffer, scores) == Q(splits * (width + 2), n), "scratch ratio")
        require((kv + buffer < kv + scores) == (n > splits * (width + 2)), "footprint")
        smaller += buffer < scores
        gain = rational(speed)
        require(gain * (kv / u + delta / u1) == kv / u1, "two-stage time")
        require(0 < gain < u / u1, "speed bound")
        require((gain > 1) == (win is not None and n >= win), "speed threshold")
        faster += gain > 1
    return faster, smaller, under, int(u == 1)


def mutations(record, shape):
    # Independently damage every field, including each individual length.
    trials = []
    for key in FIELDS - {"shape", "speedup"}:
        old = record[key]
        bad = old + 1 if type(old) is int else str(Q(old) + 1)
        trials.append({**record, key: bad})
    trials.append({**record, "shape": [0, *shape[1:]]})
    trials.append({**record, "shape": [shape[0], True, *shape[2:]]})
    for i, speed in enumerate(record["speedup"]):
        bad = list(record["speedup"])
        bad[i] = str(Q(speed) + 1)
        trials.append({**record, "speedup": bad})
    for altered in trials:
        try:
            check(altered, shape)
        except Invalid:
            continue
        raise RuntimeError("geometry corruption accepted")
    return len(trials)


def main():
    grid = product((80, 108, 132, 144), (1, 2, 4, 8), (8, 16, 32, 64),
                   (1, 2, 4, 8), (1, 2, 4, 8, 16, 32, 64), (64, 128, 256))
    totals = [0] * 4
    killed = count = 0
    with SOURCE.open(encoding="ascii") as stream:
        for shape, line in zip_longest(grid, stream):
            require(shape is not None and line is not None, "wrong record count")
            row = json.loads(line)
            try:
                result = check(row, shape)
            except Invalid as error:
                raise Invalid(f"{shape} failed {error}") from error
            totals = [a + b for a, b in zip(totals, result)]
            count += 1
            if not killed and row["break_even"] is not None:
                killed = mutations(row, shape)
    require(count == 5376 and killed == 16, "missing tests")
    faster, smaller, under, saturated = totals
    print(f"systems shapes={count} points={count * len(LENGTHS)} saturated_shapes={saturated} "
          f"faster={faster} smaller_buffer={smaller} under_5pct={under} mutations={killed}")


if __name__ == "__main__":
    main()
