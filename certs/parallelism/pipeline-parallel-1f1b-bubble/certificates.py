"""Read-only proofs over exported intervals. No scheduler imports."""
from fractions import Fraction as Q
import json


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _position(name, p, m, v, stage, j, op):
    """A strictly increasing local key, independent of any event timestamps."""
    r, c = stage % p, stage // p
    if name == "GPipe":
        return (j, 0) if op == "F" else (2 * m - j, "BW".index(op))
    if name in ("1F1B", "Interleaved"):
        # Compare the indices in the two streams, including masked positions.
        offset = (j // p) * p * v + j % p
        head = p - r if v == 1 else p * v + p - 1 - 2 * r
        if op == "F":
            return (offset + c * p - head, 2)
        return (offset + (v - c - 1) * p, "BW".index(op))
    cap = p if name == "ZB-H1" else min(m, 2 * p - 1)
    head = max(cap - 2 * r, p - r)
    return {"F": (j - head, 2), "B": (j, 0), "W": (j + cap - head, 1)}[op]


def inspect(name, p, m, v, costs, events, heavy=None):
    """Check every event and return measured rank and edge statistics."""
    require(name in ("GPipe", "1F1B", "Interleaved", "ZB-H1", "ZB-H2"), "scheme")
    require(all(type(i) is int for i in (p, m, v)) and p >= 2 and m >= p
            and v > 0 and (v > 1) == (name == "Interleaved"), "dimensions")
    n = p * v
    require(len(events) == 3 * n * m, "event count")
    rows = {}
    lanes = [[] for _ in range(p)]
    previous = -1
    for event in events:
        stage, j, op, t, u = event
        require(all(type(i) is int for i in (stage, j, t, u)), "noninteger event")
        require(0 <= stage < n and 0 <= j < m and op in ("F", "B", "W"), "identity")
        key = (stage, j, op)
        require(key not in rows, "duplicate")
        require(0 <= t < u and t >= previous, "clock")
        previous = t
        r = stage % p
        durations = heavy[1] if heavy and r == heavy[0] else costs
        require(u - t == dict(zip(("F", "B", "W"), durations))[op], "duration")
        rows[key] = t, u
        lanes[r].append(event)

    attached = name in ("GPipe", "1F1B", "Interleaved")
    # Index dependencies by the consumer. Both directions count one message
    # on the forward edge's physical link, regardless of its orientation.
    release = {}
    traffic = [0] * p
    for s in range(n):
        for j in range(m):
            f, fe = rows[s, j, "F"]
            b, be = rows[s, j, "B"]
            w, _ = rows[s, j, "W"]
            upstream = rows[s - 1, j, "F"][1] if s else 0
            require(f >= upstream, "forward edge")
            require(b >= fe, "local backward edge")
            require(w >= be, "weight edge")
            if s + 1 < n:
                require(b >= rows[s + 1, j, "B"][1], "backward edge")
                signal = rows[s + 1, j, "W" if attached else "B"][1]
                require(b >= signal, "fused signal")
                traffic[s % p] += 2
            else:
                signal = 0
            if attached:
                require(w == be, "broken backward pair")
            release[s, j, "F"] = upstream
            release[s, j, "B"] = max(fe, signal)
            release[s, j, "W"] = be

    peaks, gaps, busy, finishes = [], [], [], []
    for lane in lanes:
        position = None
        free = work = 0
        changes = {}
        for s, j, op, t, u in lane:
            require(free <= t, "overlap")
            index = _position(name, p, m, v, s, j, op)
            require(position is None or position < index, "local order")
            require(t == max(free, release[s, j, op]), "avoidable delay")
            position = index
            free = u
            work += u - t
            if op == "F":
                changes[t] = changes.get(t, 0) + 1
            if op == "W":
                changes[u] = changes.get(u, 0) - 1
        # Half-open lifetimes. Between changes the count is constant.
        live = peak = 0
        for tick in sorted(changes):
            live += changes[tick]
            require(0 <= live <= m * v, "live interval count")
            peak = max(peak, live)
        require(live == 0, "undrained activations")
        peaks.append(peak)
        busy.append(work)
        finishes.append(free)
        gaps.append(free - lane[0][3] - work)
    return {"makespan": max(finishes), "busy": busy, "peaks": peaks,
            "internal_idle": gaps, "messages": traffic}


def split_excess(p, m, name, costs):
    f, b, w = costs
    double = 0 if name == "ZB-H1" else min(m - p, p - 1)
    single = p - 1 - double
    return (single * max(f, b, b + f - w)
            + double * max(f, b - f, b + f - 2 * w))


def certify(name, p, m, v, costs, events):
    stats = inspect(name, p, m, v, costs, events)
    span = stats["makespan"]
    work = m * v * sum(costs)
    require(stats["busy"] == [work] * p, "rank work")
    idle = span - work
    bubble = Q(idle, span)
    peak = stats["peaks"]
    traffic = stats["messages"]
    require(traffic == [2 * m * v] * (p - 1) + [2 * m * (v - 1)], "links")
    total = Q(sum(traffic), 2 * m * (p - 1))
    require(total == Q(p * v - 1, p - 1), "communication")
    stats.update(bubble=str(bubble), idle_time=str(Q(idle, v)),
                 peak_ratio=str(Q(max(peak), p * v)), link_factor=str(Q(traffic[0], 2 * m)),
                 total_factor=str(total))
    classic = Q(p - 1, m + p - 1)
    if name.startswith("ZB-"):
        cap = p if name == "ZB-H1" else min(m, 2 * p - 1)
        require(peak == [cap] * p, "split memory")
        excess = split_excess(p, m, name, costs)
        require(0 < bubble < classic, "split improvement")
        f, b, w = costs
        gap_free = cap == 2 * p - 1 and b <= f and f + b <= 2 * w
        require((not any(stats["internal_idle"])) == gap_free, "gap condition")
        if len(set(costs)) == 1:
            gaps = [(p - 1 - max(r, cap - p)) * costs[0] for r in range(p)]
            require(stats["internal_idle"] == gaps, "split idle")
            require((sum(gaps) == 0) == (cap == 2 * p - 1), "fill threshold")
            if name == "ZB-H2":
                stats["fill_threshold"] = 2 * p - 1
    else:
        excess = (p - 1) * sum(costs)
        if v == 1:
            expected = [m] * p if name == "GPipe" else list(range(p, 0, -1))
            require(peak == expected and bubble == classic, "flush law")
            if name == "1F1B":
                require(Q(m, peak[0]) == Q(m, p), "activation savings")
                stats["memory_saving"] = str(Q(m, peak[0]))
        elif m % p == 0:
            require(peak == [min(m * v, p * v + p - 1 - 2 * r)
                             for r in range(p)], "chunk ceiling")
            ratio = min(Q(m, p), 1 + Q(p - 1, p * v))
            require(Q(max(peak), p * v) == ratio, "chunk memory")
            require(Q(idle, v * excess) == Q(1, v), "bubble time")
            require(bubble == Q(p - 1, m * v + p - 1), "interleaved fraction")
        else:
            # The last incomplete group has no divisibility guarantee.
            excess = None
    if excess is not None:
        require(idle == excess and bubble == Q(excess, work + excess), "makespan law")
        stats["residual"] = str(bubble - Q(excess, work + excess))
    return stats


def check_claims(spec, events, claims):
    # Value equality would conflate JSON true, 1 and 1.0.
    measured = certify(*spec, events)
    require(json.dumps(measured, sort_keys=True) == json.dumps(claims, sort_keys=True),
            "certificate mismatch")
    return measured
