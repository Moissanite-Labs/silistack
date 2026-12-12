"""A block trie with pinned paths, checked against a flat set of full prefixes."""

from copy import deepcopy
from fractions import Fraction
from itertools import product


class Node:
    def __init__(self):
        self.children = {}
        self.refs = 0
        self.last = 0
        self.moment = 0  # sum of (position + 1) times token through this block


class Radix:
    """Count complete blocks only. The root and private tail workspace are free."""

    def __init__(self, capacity, width):
        if capacity < 0 or width < 1:
            raise ValueError("invalid capacity or block width")
        self.capacity = capacity
        self.width = width
        self.root = Node()
        self.size = 0
        self.active = {}

    def match(self, tokens):
        node = self.root
        path = []
        b = self.width
        for end in range(b, len(tokens) + 1, b):
            node = node.children.get(tuple(tokens[end - b:end]))
            if node is None:
                break
            path.append(node)
        return path

    def nodes(self):
        stack = [((), self.root)]
        while stack:
            path, parent = stack.pop()
            for block, node in parent.children.items():
                stack.append((path + block, node))
                yield path + block, node, parent

    def evict(self):
        leaves = ((n.last, p, parent) for p, n, parent in self.nodes()
                  if not n.children and not n.refs)
        _, path, parent = min(leaves)
        del parent.children[path[-self.width:]]
        self.size -= 1
        return list(path)

    def step(self, rid, tokens, tick):
        if tokens is None:
            if rid not in self.active:
                raise ValueError("inactive request")
            for node in self.active.pop(rid):
                node.refs -= 1
            return "finish", 0, [], None
        if rid in self.active or not tokens:
            raise ValueError("duplicate or empty request")

        path = self.match(tokens)
        hits = len(path)
        b = self.width
        # Each unprotected subtree can be reclaimed in leaf-to-root order.
        free = self.capacity - self.size
        free += sum(not n.refs and n not in path for _, n, _ in self.nodes())
        if len(tokens) // b - hits > free:
            return "reject", 0, [], None

        for node in path:
            node.refs += 1
            node.last = tick
        parent = path[-1] if path else self.root
        total = parent.moment
        victims = []
        for i in range(hits * b, len(tokens)):
            total += (i + 1) * tokens[i]
            if (i + 1) % b == 0:
                if self.size == self.capacity:
                    victims.append(self.evict())
                node = Node()
                node.refs, node.last, node.moment = 1, tick, total
                parent.children[tuple(tokens[i + 1 - b:i + 1])] = node
                self.size += 1
                path.append(node)
                parent = node
        self.active[rid] = path
        n = len(tokens)
        return "start", hits, victims, str(Fraction(2 * total, n * (n + 1)))

    def state(self):
        rows = sorted([[list(p), n.refs, n.last, n.moment]
                       for p, n, _ in self.nodes()])
        if len(rows) != self.size or self.size > self.capacity:
            raise ValueError("invalid resident block count")
        return rows


class Replay:
    """Independent admission and replacement using whole token prefixes."""

    def __init__(self, capacity, width):
        self.capacity = capacity
        self.width = width
        self.resident = {}  # full prefix -> last successful start
        self.active = {}    # request -> set of required full prefixes

    def prefixes(self, tokens):
        return {tuple(tokens[:i]) for i in range(1, len(tokens) + 1) if i % self.width == 0}

    def step(self, rid, tokens, tick):
        if tokens is None:
            if rid not in self.active:
                raise ValueError("inactive request")
            del self.active[rid]
            return "finish", 0, [], None
        if rid in self.active or not tokens:
            raise ValueError("duplicate or empty request")

        incoming = self.prefixes(tokens)
        required = incoming.union(*self.active.values())
        if len(required) > self.capacity:
            return "reject", 0, [], None
        hits = len(incoming.intersection(self.resident))
        self.active[rid] = incoming

        # Plan the complete replacement before committing any cache changes.
        plan = self.resident | dict.fromkeys(incoming, tick)
        victims = []
        while len(plan) > self.capacity:
            internal = {p[:-self.width] for p in plan}
            leaves = plan.keys() - required - internal
            victim = min(leaves, key=lambda p: (plan[p], p))
            del plan[victim]
            victims.append(list(victim))
        self.resident = plan
        weights = range(1, len(tokens) + 1)
        denominator = sum(weights)
        output = sum(Fraction(j, denominator) * t for j, t in zip(weights, tokens))
        return "start", hits, victims, str(output)

    def state(self):
        if len(self.resident) > self.capacity:
            raise ValueError("over capacity")
        for need in self.active.values():
            if not need.issubset(self.resident):
                raise ValueError("lost an in-flight prefix")
        rows = []
        for p, age in sorted(self.resident.items()):
            if len(p) > self.width and p[:-self.width] not in self.resident:
                raise ValueError("dangling parent")
            refs = sum(p in need for need in self.active.values())
            rows.append([list(p), refs, age, sum(i * t for i, t in enumerate(p, 1))])
        return rows


def _same(actual, expected):
    """Reject silent bool/int and float/int substitutions in JSON."""
    if type(actual) is not type(expected):
        raise ValueError("field type mismatch")
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError("field set mismatch")
        for key, value in expected.items():
            _same(actual[key], value)
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            raise ValueError("length mismatch")
        for item, value in zip(actual, expected):
            _same(item, value)
    elif actual != expected:
        raise ValueError("claim mismatch")


def _traces():
    # A rejected request changes neither recency nor the set of pinned blocks.
    yield 5, 1, [
        [0, [1, 2, 3]], [1, [1, 2, 4]], [2, [1, 2, 3]], [3, [9, 8]],
        [0, None], [2, None], [3, [9, 8]], [4, [1, 2]], [1, None], [3, None],
        [5, [1, 2, 5, 6]], [5, None], [6, [7, 8, 9]], [7, [1, 2, 3]],
        [4, None], [8, [7, 8]], [6, None], [9, [1, 2, 3]], [9, None], [8, None],
        [10, [9, 8, 7, 6, 5, 4]], [10, [7, 8, 2, 4, 5]], [10, None],
    ]
    yield 1, 1, [
        [0, [3]], [1, [3]], [2, [4]], [0, None], [2, [4]], [1, None],
        [2, [4]], [2, None], [3, [4, 5]],
    ]
    # Two three-block stems exceed half capacity, but a block survives each swap.
    events = []
    for rid in range(6):
        start = 1 + (rid % 2) * 10
        events.extend([[rid, list(range(start, start + 6)) + [100 + rid]], [rid, None]])
    yield 4, 2, events


def _trace(capacity, width, events):
    cache = Radix(capacity, width)
    steps = []
    hits = eligible = 0
    for tick, (rid, payload) in enumerate(events, 1):
        tokens = None if payload is None else tuple(payload)
        status, count, victims, output = cache.step(rid, tokens, tick)
        if status == "start":
            eligible += len(tokens) // width
            hits += count
        steps.append(dict(status=status, hits=count, evicted=victims,
                          output=output, resident=cache.state()))
    if cache.active:
        raise ValueError("unfinished requests")
    return dict(kind="lru", capacity=capacity, block_size=width, events=events,
                steps=steps, hits=hits, eligible=eligible, rate=str(Fraction(hits, eligible)) if eligible else None)


def _verify_trace(record, capacity, width, events):
    replay = Replay(capacity, width)
    expected = []
    misses = total = 0
    for when, (rid, seq) in enumerate(events, 1):
        old = set(replay.resident)
        status, hits, victims, answer = replay.step(rid, tuple(seq) if seq is not None else None, when)
        if status == "start":
            # Each new path element costs one miss. Count insertions directly.
            misses += len(replay.resident.keys() - old)
            total += len(replay.active[rid])
        expected.append(dict(output=answer, status=status, hits=hits, evicted=victims,
                             resident=replay.state()))
    if replay.active:
        raise ValueError("active requests left after replay")
    _same(record, dict(kind="lru", capacity=capacity, block_size=width, events=events,
                       steps=expected, eligible=total, hits=total - misses,
                       rate=str(1 - Fraction(misses, total)) if total else None))


def _transition(tree, replay, rid, tokens, tick):
    result = tree.step(rid, tokens, tick)
    if result != replay.step(rid, tokens, tick) or tree.state() != replay.state():
        raise ValueError("cache disagrees with replay")
    if tree.active.keys() != replay.active.keys():
        raise ValueError("active set mismatch")
    for request, required in replay.active.items():
        path = max(required, key=len, default=())
        if tree.active[request] != tree.match(path):
            raise ValueError("stale live reference")
    return result


def _signature(replay):
    # Ticks affect eviction only through their weak order. Quotient out idle time.
    rank = {t: i for i, t in enumerate(sorted(set(replay.resident.values())))}
    cache = tuple(sorted((p, rank[t]) for p, t in replay.resident.items()))
    live = tuple(sorted((i, tuple(sorted(s))) for i, s in replay.active.items()))
    return cache, live


def exhaustive():
    """Explore all reachable states with two clients and binary paths of length 1 or 2."""
    paths = [p for n in (1, 2) for p in product((0, 1), repeat=n)]
    count = 0
    for capacity in (1, 2, 3):
        pending = [(Radix(capacity, 1), Replay(capacity, 1), 1)]
        seen = set()
        while pending:
            tree, replay, tick = pending.pop()
            key = _signature(replay)
            if key in seen:
                continue
            seen.add(key)
            for rid in (0, 1):
                actions = [None] if rid in replay.active else paths
                for tokens in actions:
                    trial, oracle = deepcopy((tree, replay))
                    _transition(trial, oracle, rid, tokens, tick)
                    count += 1
                    if _signature(oracle) not in seen:
                        pending.append((trial, oracle, tick + 1))
    return count


def stack_check():
    """Exhaust the serial length-three batches on the same six binary paths."""
    alphabet = [(0,), (1,), (0, 0), (0, 1), (1, 0), (1, 1)]
    count = 0
    for batch in product(alphabet, repeat=3):
        caches = [Radix(c, 1) for c in range(2, 7)]
        for tick, request in enumerate(batch, 1):
            previous, lower = set(), 0
            for cache in caches:
                status, hits, _, _ = cache.step(0, request, tick)
                if status != "start":
                    raise ValueError("unexpected rejection")
                cache.step(0, None, tick)
                resident = {p for p, _, _ in cache.nodes()}
                if not previous <= resident or hits < lower:
                    raise ValueError("capacity inclusion")
                previous, lower = resident, hits
                count += 1
    return count


def _batch(k, tail):
    """Two disjoint stems, with an optional private one-token tail."""
    return [tuple(range(1 + 16 * (i % 2), 17 + 16 * (i % 2))) + ((100 + i,) if tail else ())
            for i in range(2 * k)]


def _schedule(requests, greedy):
    tree = Radix(4, 4)
    replay = Replay(4, 4)
    waiting = list(range(len(requests)))
    outputs = [None] * len(waiting)
    order, hits = [], []
    while waiting:
        # The first maximum wins. Recompute every score after each completion.
        rid = max(waiting, key=lambda i: len(tree.match(requests[i]))) if greedy else waiting[0]
        waiting.remove(rid)
        tick = 2 * len(order) + 1
        for when, tokens in [(tick, requests[rid]), (tick + 1, None)]:
            result = _transition(tree, replay, rid, tokens, when)
            if tokens is not None:
                order.append(rid)
                hits.append(result[1])
                outputs[rid] = result[3]

    saved = 4 * sum(hits)
    n = sum(map(len, requests))
    eligible = sum(len(seq) // 4 for seq in requests)
    return dict(order=order, hits=hits, outputs=outputs, computed=n - saved,
                eligible_rate=str(Fraction(sum(hits), eligible)),
                token_rate=str(Fraction(saved, n)))


def _schedule_proof(k, greedy, tail):
    # Every admitted stem fills the cache. Switching families is a cold start.
    order = list(range(2 * k))
    if greedy:
        order = order[::2] + order[1::2]
    hits = ([0] + [4] * (k - 1)) * 2 if greedy else [0] * (2 * k)
    # sum(j^2, j=1..16) = 1496, sum(j, j=1..16) = 136.
    weight = 17 if tail else 0
    outputs = [str(Fraction(1496 + 136 * 16 * (i % 2) + weight * (100 + i), 136 + weight))
               for i in range(2 * k)]
    rate = Fraction(k - 1, k) if greedy else Fraction(0)
    work = (32 if greedy else 32 * k) + (2 * k if tail else 0)
    return dict(order=order, hits=hits, outputs=outputs, computed=work,
                eligible_rate=str(rate), token_rate=str(rate * Fraction(16, 17 if tail else 16)))


def records():
    for spec in _traces():
        yield _trace(*spec)
    for k, tail in product((4, 8, 16), (True, False)):
        requests = _batch(k, tail)
        yield dict(kind="schedule", k=k, tail=tail, requests=list(map(list, requests)),
                   capacity=4, block_size=4, fifo=_schedule(requests, False),
                   lpm=_schedule(requests, True))


def verify(record):
    if type(record) is not dict:
        raise ValueError("expected object")
    if record.get("kind") == "lru":
        for spec in _traces():
            if record.get("capacity") == spec[0]:
                _verify_trace(record, *spec)
                return
    if record.get("kind") == "schedule" and record.get("k") in (4, 8, 16):
        k = record["k"]
        tail = record.get("tail")
        if type(k) is not int or type(tail) is not bool:
            raise ValueError("bad batch parameters")
        inputs = [[t + 16 * (i & 1) for t in range(1, 17)] for i in range(2 * k)]
        if tail:
            for i, row in enumerate(inputs):
                row.append(i + 100)
        _same(record, dict(kind="schedule", k=k, tail=tail, requests=inputs,
                           capacity=4, block_size=4, fifo=_schedule_proof(k, False, tail),
                           lpm=_schedule_proof(k, True, tail)))
        return
    raise ValueError("unknown cache case")


def mutations():
    trace, _, _, schedule, *_ = records()
    faults = [
        (trace, ("steps", 2, "resident", 0, 1), 2),       # lost reference
        (trace, ("steps", 2, "resident", 0, 2), 1),       # stale access time
        (trace, ("steps", 2, "resident", 0, 3), -1),      # bad cached moment
        (trace, ("steps", 2, "resident"), trace["steps"][2]["resident"][1:]),
        (trace, ("steps", 3, "status"), "start"),         # overcommit
        (trace, ("steps", 6, "evicted"), [[1, 2, 4]]),   # pinned leaf
        (trace, ("steps", 10, "evicted"), [[9, 8], [1, 2, 4]]),
        (trace, ("steps", 1, "hits"), 3),
        (trace, ("hits",), 0),
        (trace, ("rate",), "1"),
        (schedule, ("tail",), False),
        (schedule, ("lpm", "order", 1), 1),
        (schedule, ("fifo", "hits", 0), False),
        (schedule, ("fifo", "outputs", 0), "0"),
        (schedule, ("lpm", "computed"), 32),
        (schedule, ("lpm", "eligible_rate"), "0"),
        (schedule, ("lpm", "token_rate"), "3/4"),
    ]
    for source, path, bad in faults:
        copy = deepcopy(source)
        parent = copy
        for key in path[:-1]:
            parent = parent[key]
        parent[path[-1]] = bad
        try:
            verify(copy)
        except ValueError:
            continue
        raise ValueError(f"undetected cache corruption at {path}")
    return len(faults)
