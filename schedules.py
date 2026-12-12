"""Rank-local instructions and an earliest-start integer clock."""
from graphlib import TopologicalSorter

SCHEMES = ("GPipe", "1F1B", "Interleaved", "ZB-H1", "ZB-H2")


def _stream(p, m, v, rank):
    """Visit chunks in groups of p microbatches before masking a partial group."""
    for group in range(0, m, p):
        for c in range(v):
            for j in range(group, group + p):
                yield (c * p + rank, j), ((v - 1 - c) * p + rank, j)


def _attached(scheme, p, m, v, rank):
    if scheme == "Interleaved":
        pairs = list(_stream(p, m, v, rank))
    else:
        pairs = [((rank, j), (rank, j)) for j in range(m)]
    forward, backward = zip(*pairs)
    d = p - 1 - rank
    if scheme == "GPipe":
        warm = m
        backward = backward[::-1]
    elif scheme == "1F1B":
        warm = d + 1
    else:
        warm = min(len(pairs), (v - 1) * p + 2 * d + 1)
    for stage, j in forward[:warm]:
        yield stage, j, "F"
    for i, (stage, j) in enumerate(backward):
        yield stage, j, "B"
        yield stage, j, "W"
        if i + warm < len(pairs):
            yield (*forward[i + warm], "F")


def _split(scheme, p, m, rank):
    # H2 uses an intermediate fill when fewer than 2p-1 inputs are available.
    limit = p if scheme == "ZB-H1" else min(m, 2 * p - 1)
    delay = rank + min(rank, limit - p)
    warm = limit - delay
    for j in range(warm):
        yield rank, j, "F"
    for j in range(m):
        yield rank, j, "B"
        if j >= delay:
            yield rank, j - delay, "W"
        if j + warm < m:
            yield rank, j + warm, "F"
    for j in range(m - delay, m):
        yield rank, j, "W"


def schedule(scheme, p, m, v=1, durations=(1, 1, 1), heavy=None):
    """Return (logical stage, input, operation, start, end) in 1/v time units.

    Durations give F, B, W ticks per chunk. To override one rank pass
    heavy=(rank, (f, b, w)). Attached schedules transmit only after W.
    """
    if (scheme not in SCHEMES or any(type(x) is not int for x in (p, m, v))
            or p < 2 or m < p or v < 1 or (scheme == "Interleaved") != (v > 1)):
        raise ValueError("invalid schedule parameters")
    costs = [durations] * p
    if heavy is not None:
        rank, override = heavy
        if type(rank) is not int or not 0 <= rank < p:
            raise ValueError("invalid rank")
        costs[rank] = override
    for triple in costs:
        if len(triple) != 3 or any(type(t) is not int or t < 1 for t in triple):
            raise ValueError("durations must be positive integers")

    split = scheme.startswith("ZB-")
    dag = TopologicalSorter()
    parents = {}
    for r in range(p):
        program = _split(scheme, p, m, r) if split else _attached(scheme, p, m, v, r)
        previous = None
        for key in program:
            s, j, op = key
            if j >= m:
                continue
            deps = [previous] if previous is not None else []
            if op == "F" and s:
                deps.append((s - 1, j, "F"))
            if op == "B":
                deps.append((s, j, "F"))
                if s + 1 < p * v:
                    deps.append((s + 1, j, "B" if split else "W"))
            if op == "W":
                deps.append((s, j, "B"))
            parents[key] = deps
            dag.add(key, *deps)
            previous = key

    events = []
    clock = {}
    for key in dag.static_order():
        s, j, op = key
        start = max((clock[x] for x in parents[key]), default=0)
        clock[key] = start + costs[s % p]["FBW".index(op)]
        events.append((*key, start, clock[key]))
    return sorted(events, key=lambda e: (e[3], e[0]))
