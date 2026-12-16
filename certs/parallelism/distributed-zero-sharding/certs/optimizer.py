"""Replay distributed updates against a dense rational trajectory."""

import json
from copy import deepcopy
from fractions import Fraction
from math import isqrt


def require(condition, message):
    if not condition:
        raise ValueError(message)


def vector(values, width):
    require(type(values) is list and len(values) == width, "vector width")
    result = []
    for text in values:
        require(type(text) is str, "rational type")
        try:
            x = Fraction(text)
        except ZeroDivisionError as error:
            raise ValueError("zero denominator") from error
        require(str(x) == text, "noncanonical rational")
        result.append(x)
    return result


def wire(values):
    # Reduced numerator/positive denominator strings, delimited by JSON arrays.
    return json.dumps(values, default=str, separators=(",", ":")).encode("ascii")


def reduce_scatter(n, contribution):
    # A packet starts one hop past its owner, then visits each rank in order.
    packets = [contribution(r, (r - 1) % n) for r in range(n)]
    for hop in range(1, n):
        outgoing = []
        for rank in range(n):
            local = contribution(rank, (rank - hop - 1) % n)
            incoming = packets[rank - 1]
            outgoing.append([x + y for x, y in zip(local, incoming, strict=True)])
        packets = outgoing
    return [[x / n for x in packet] for packet in packets]


def gather(shards):
    packets = list(enumerate(shards))
    n = len(shards)
    views = [{r: values} for r, values in packets]
    for _ in range(1, n):
        packets = packets[-1:] + packets[:-1]
        for rank, (owner, values) in enumerate(packets):
            views[rank][owner] = values
    return [[x for i in range(n) for x in view[i]] for view in views]


def advance(state, gradient, t):
    weight, first = state[:2]
    if len(state) == 2:
        velocity = 2 * first / 3 + gradient
        return weight - velocity / 7, velocity

    m = (2 * first + gradient) / 3
    v = (state[2] + gradient * gradient) / 2
    corrected = v * 2**t / (2**t - 1)
    root = Fraction(isqrt(corrected.numerator), isqrt(corrected.denominator))
    require(root * root == corrected, "Adam square root outside Q")
    direction = m * 3**t / (3**t - 2**t) / (root + Fraction(1, 19))
    return weight - direction / 7, m, v


def replay(row, stage, fault=None):
    n = row["ranks"]
    size = len(row["initial"])
    width = (size + n - 1) // n
    spans = [slice(i * width, (i + 1) * width) for i in range(n)]
    initial = vector(row["initial"], size)
    fields = 3 if row["algorithm"] == "adam" else 2
    zeros = (Fraction(0),) * (fields - 1)
    master = [(x, *zeros) for x in initial]
    states = [master[:] if stage == 0 else master[s] for s in spans]
    params = [initial[:] if stage < 3 else initial[s] for s in spans]
    reference = wire(initial)

    for t, step in enumerate(row["steps"], 1):
        require(type(step) is dict and set(step) == {"targets", "after"}
                and type(step["targets"]) is list and len(step["targets"]) == n
                and type(step["after"]) is list and len(step["after"]) == size,
                "step shape")
        targets = [vector(values, size) for values in step["targets"]]
        expected = [vector(values, fields) for values in step["after"]]
        if stage == 3:
            forward = gather(params)
            if t == 2 and fault == "forward":
                forward[0][-1] += 1
            require(all(wire(v) == reference for v in forward), "forward gather")
            del forward
            full = gather(params)
            if t == 2 and fault == "backward":
                full[0][-1] += 1
            require(all(wire(v) == reference for v in full), "backward gather")
        else:
            full = params

        def gradient(rank, span):
            return [x - y for x, y in zip(full[rank][span], targets[rank][span], strict=True)]

        if stage < 2:
            # Full local gradient buffers, then reduce to owners.
            local = [gradient(rank, slice(None)) for rank in range(n)]
            averages = reduce_scatter(n, lambda r, k: local[r][spans[k]])
        else:
            # Stream only the active bucket from each rank's local loss.
            averages = reduce_scatter(n, lambda r, k: gradient(r, spans[k]))
        del full
        if stage == 0:
            averages = gather(averages)

        if t == 2 and fault == "unscaled":
            averages[-1] = [x * n for x in averages[-1]]
        if t == 2 and fault == "stale moment":
            states[0][0] = (states[0][0][0], *zeros)

        states = [[advance(s, g, t) for s, g in zip(block, gradients, strict=True)]
                  for block, gradients in zip(states, averages, strict=True)]
        for rank, block in enumerate(states):
            wanted = expected if stage == 0 else expected[spans[rank]]
            require(wire(block) == wire(wanted), f"state mismatch at {t}, stage {stage}")

        updates = [[entry[0] for entry in block] for block in states]
        # For stage 3 this reconstruction is an observer outside training traffic.
        replicas = updates if stage == 0 else gather(updates)
        if t == 2 and fault == "corrupt replica":
            replicas[-1][0] += 1
        reference = wire([entry[0] for entry in expected])
        require(all(wire(v) == reference for v in replicas),
                f"parameter mismatch at {t}, stage {stage}")
        params = updates if stage == 3 else replicas
        del replicas


def verify(rows):
    remaining = {(name, n, size) for name in ("adam", "momentum")
                 for n in (1, 2, 3, 4, 5, 8) for size in (1, 2 * n, 2 * n + 1)}
    mutations = 0
    for row in rows:
        require(type(row) is dict and set(row) == {"algorithm", "ranks", "initial", "steps"}
                and type(row["algorithm"]) is str and type(row["initial"]) is list
                and type(row["steps"]) is list, "optimizer schema")
        name, n, size = row["algorithm"], row["ranks"], len(row["initial"])
        key = name, n, size
        require(type(n) is int and key in remaining and len(row["steps"]) == 5,
                "invalid optimizer case")
        remaining.remove(key)
        for stage in range(4):
            replay(row, stage)
            if (n, size) != (4, 8):
                continue
            faults = ["unscaled", "stale moment", "corrupt replica"]
            if stage == 3:
                faults.extend(["forward", "backward"])
            for fault in faults:
                try:
                    replay(row, stage, fault)
                except ValueError:
                    mutations += 1
                    continue
                raise ValueError(f"accepted optimizer fault {fault} in stage {stage}")
        if (n, size) == (4, 8):
            for field in range(len(row["steps"][-1]["after"][0])):
                bad = deepcopy(row)
                entry = bad["steps"][-1]["after"][0]
                entry[field] = str(Fraction(entry[field]) + 1)
                try:
                    replay(bad, 3)
                except ValueError:
                    mutations += 1
                    continue
                raise ValueError("accepted corrupted optimizer state")
    require(not remaining, "missing optimizer cases")
    return mutations
