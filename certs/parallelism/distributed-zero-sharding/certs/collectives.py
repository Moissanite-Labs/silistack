"""Replay synchronous sends. A packet carries values and the set of source ranks."""

from collections import deque
from copy import deepcopy
from fractions import Fraction
from math import ceil


# One full-payload equivalent for each listed operation.
STEPS = (
    ("reduce", "gather"),             # AllReduce gradients
    ("reduce", "gather"),             # gather updated parameters
    ("reduce", "gather"),
    ("gather", "gather", "reduce"),   # forward, backward, gradients
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def shortest(n):
    """Independent one-item lower bound for small n, allowing free local unions."""
    initial = tuple(1 << i for i in range(n))
    full = (1 << n) - 1
    queue = deque([(initial, 0)])
    seen = {initial}
    while queue:
        state, cost = queue.popleft()
        if all(mask == full for mask in state):
            return cost
        for incoming in state:
            for dest, local in enumerate(state):
                union = local | incoming
                if union != local:
                    after = state[:dest] + (union,) + state[dest + 1:]
                    if after not in seen:
                        seen.add(after)
                        queue.append((after, cost + 1))
    raise ValueError("unreachable AllReduce")


def route(name, n, step, src, reducing):
    if name == "ring":
        start = (src - step - int(reducing)) % n
        return (src + 1) % n, start, start + 1
    stride = n >> (step + 1) if reducing else 1 << step
    peer = src ^ stride
    group = peer if reducing else src
    start = group - group % stride
    return peer, start, start + stride


def replay(name, rounds, buffers, reducing, fault):
    n = len(buffers)
    depth = n - 1 if name == "ring" else n.bit_length() - 1
    require(len(rounds) == depth, "round count")
    sent = [0] * n
    received = [0] * n
    for step, packets in enumerate(rounds):
        # No receives become visible until every sender has posted its packet.
        require(sorted(p[0] for p in packets) == list(range(n)), "sender permutation")
        require(sorted(p[1] for p in packets) == list(range(n)), "receiver permutation")
        transit = []
        for src, dst, lo, hi in packets:
            require((dst, lo, hi) == route(name, n, step, src, reducing), "route")
            for shard in range(lo, hi):
                require(shard in buffers[src], "send before receipt")
                block = buffers[src][shard]
                if reducing:
                    del buffers[src][shard]
                transit.append((dst, shard, block))
                sent[src] += len(block[1])
                received[dst] += len(block[1])
        if step == 0 and fault:
            dst, shard, (mask, values) = transit[0]
            if fault == "value":
                values = (values[0] ^ 1,) + values[1:]
            elif fault == "support":
                mask = (1 << n) - 1 if reducing else 0
            transit[0] = dst, shard, (mask, values)
        for dst, shard, (mask, values) in transit:
            if reducing:
                require(shard in buffers[dst], "missing local contribution")
                local, other = buffers[dst][shard]
                require(not mask & local, "repeated contribution")
                mask |= local
                values = tuple(x + y for x, y in zip(values, other, strict=True))
            else:
                require(shard not in buffers[dst], "overwritten shard")
            buffers[dst][shard] = mask, values
    require(sent == received and len(set(sent)) == 1, "unbalanced phase")
    return sent[0]


def check(row, reduce_fault=None, gather_fault=None):
    require(set(row) == {"ranks", "schedule", "item_bytes", "input", "sum", "reduce",
                         "gather", "ideal_step", "wire_step", "allreduce_bound", "ratio"},
            "collective schema")
    n, name, b, inputs = (row[k] for k in ("ranks", "schedule", "item_bytes", "input"))
    require(n > 0 and len(inputs) == n and b in (2, 4), "input shape")
    require(name == "ring" or (name == "rabenseifner" and n & (n - 1) == 0), "schedule")
    size = len(inputs[0])
    require(size > 0 and all(len(v) == size for v in inputs), "vector length")
    width = ceil(Fraction(size, n))
    pad = n * width - size
    require(0 <= pad < n, "padding")
    expected = [sum(v[j] for v in inputs) for j in range(size)]
    require(row["sum"] == expected, "dense reference")
    # A sum of absolute values bounds every partial sum in any order.
    limit = 1 << (8 * b - 1)
    require(all(sum(abs(v[j]) for v in inputs) < limit for j in range(size)), "item range")
    buffers = []
    for r, v in enumerate(inputs):
        padded = v + [0] * pad
        buffers.append({j: (1 << r, tuple(padded[j * width:(j + 1) * width]))
                        for j in range(n)})
    rs = replay(name, row["reduce"], buffers, True, reduce_fault)
    full = (1 << n) - 1
    target = expected + [0] * pad
    for r, shards in enumerate(buffers):
        require(list(shards) == [r], "wrong owner")
        mask, values = shards[r]
        require(mask == full and list(values) == target[r * width:(r + 1) * width],
                "ReduceScatter residual")
    ag = replay(name, row["gather"], buffers, False, gather_fault)
    for shards in buffers:
        require(set(shards) == set(range(n)), "incomplete gather")
        require(all(mask == full for mask, _ in shards.values()), "incomplete support")
        require([x for j in range(n) for x in shards[j][1]] == target, "AllGather residual")

    # In independent item units the global lower bounds are (n-1)*size
    # per phase and 2*(n-1)*size for any AllReduce. Round only after averaging.
    phase = Fraction((n - 1) * size, n)
    lower = ceil(2 * phase) * b
    require(row["allreduce_bound"] == lower <= (rs + ag) * b, "integer lower bound")
    require(rs == ag and n * rs == (n - 1) * (size + pad), "phase volume")
    if pad == 0:
        require(lower == (rs + ag) * b and phase == rs, "bandwidth optimality")

    # One reduction in every stage. Stage 3 releases and regathers parameters.
    costs = {"reduce": rs, "gather": ag}
    wire = [b * sum(costs[op] for op in step) for step in STEPS]
    ideal = [str(b * phase * len(step)) for step in STEPS]
    require(row["wire_step"] == wire and row["ideal_step"] == ideal, "step bytes")
    ratio = str(Fraction(wire[3], wire[0])) if wire[0] else "undefined"
    require(row["ratio"] == ratio == ("3/2" if n >= 2 else "undefined"), "step ratio")


def verify(rows):
    # Symbolic coefficients of M and M/n. The denominator is positive for M>0,n>1.
    coefficients = [(len(step), -len(step)) for step in STEPS]
    full = coefficients[3]
    for base in coefficients[:3]:
        require(all(3 * x == 2 * y for x, y in zip(base, full, strict=True)), "ratio identity")
    for n in range(1, 5):
        require(shortest(n) == 2 * (n - 1), "one-item lower bound")
    seen = set()
    for row in rows:
        check(row)
        key = row["ranks"], row["schedule"], len(row["input"][0]), row["item_bytes"]
        require(key not in seen, "duplicate collective")
        seen.add(key)
    expected = {(n, algorithm, length, unit)
                for n in (*range(1, 10), 13, 16, 31, 32)
                for algorithm in ("ring", "rabenseifner")
                if algorithm == "ring" or n in (1, 2, 4, 8, 16, 32)
                for length, unit in ((1, 2), (n + 1, 4), (3 * n, 2))}
    require(seen == expected, "collective census")

    killed = 0
    for base_row in rows:
        if base_row["ranks"] != 4 or len(base_row["sum"]) != 5:
            continue
        variants = []
        for phase in ("reduce", "gather"):
            for field in range(4):
                bad = deepcopy(base_row)
                bad[phase][0][0][field] ^= 1
                variants.append(bad)
            bad = deepcopy(base_row)
            bad[phase].pop()
            variants.append(bad)
            bad = deepcopy(base_row)
            bad[phase][0][0] = bad[phase][0][1]
            variants.append(bad)
        for field in ("wire_step", "ideal_step", "sum"):
            bad = deepcopy(base_row)
            bad[field][-1] = 0
            variants.append(bad)
        for field in ("ratio", "allreduce_bound"):
            variants.append({**base_row, field: 1})
        bad = deepcopy(base_row)
        bad["input"][2][1] += 1
        variants.append(bad)
        for variant in variants:
            try:
                check(variant)
            except ValueError:
                killed += 1
            else:
                raise ValueError("accepted collective mutation")
        for rs, ag, reason in (("support", None, "repeated contribution"),
                               ("value", None, "ReduceScatter residual"),
                               (None, "support", "incomplete support"),
                               (None, "value", "AllGather residual")):
            try:
                check(base_row, rs, ag)
            except ValueError as exc:
                require(str(exc) == reason, "wrong packet fault diagnosis")
                killed += 1
            else:
                raise ValueError("accepted corrupt packet")
    return killed
