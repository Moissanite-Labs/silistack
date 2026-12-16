"""Paged token storage, independent logical replays and corruption witnesses."""


class OOM(MemoryError):
    """Insufficient free blocks for an atomic operation."""


class Violation(RuntimeError):
    """A checked invariant failed."""


class Pool:
    """Every physical block has B token slots. None marks unoccupied slots."""

    def __init__(self, block_size, blocks):
        if block_size < 1 or blocks < 0:
            raise ValueError("invalid pool geometry")
        self.B = block_size
        self.M = blocks
        self.free = set(range(blocks))
        self.ref = [0] * blocks
        self.slots = [[None] * block_size for _ in range(blocks)]
        self.table = {}
        self.length = {}
        self.copies = 0

    def choose(self):
        return min(self.free)

    def _take(self):
        if not self.free:
            raise OOM
        p = self.choose()
        self.free.remove(p)
        self.ref[p] = 1
        return p

    def _drop(self, p):
        if self.ref[p] <= 0:
            raise Violation("double free")
        self.ref[p] -= 1
        if not self.ref[p]:
            self.slots[p] = [None] * self.B
            self.free.add(p)

    def alloc_prompt(self, s, tokens):
        if s in self.table:
            raise ValueError("duplicate sequence")
        if len(tokens) > len(self.free) * self.B:
            raise OOM
        row = []
        for i in range(0, len(tokens), self.B):
            p = self._take()
            chunk = tokens[i:i + self.B]
            self.slots[p][:len(chunk)] = chunk
            row.append(p)
        self.table[s] = row
        self.length[s] = len(tokens)

    def fork_sequence(self, parent, child):
        if child in self.table:
            raise ValueError("duplicate sequence")
        row = self.table[parent].copy()
        for p in row:
            self.ref[p] += 1
        self.table[child] = row
        self.length[child] = self.length[parent]

    def _shared(self, p):
        return self.ref[p] > 1

    def append_token(self, s, token):
        row = self.table[s]
        offset = self.length[s] % self.B
        if offset == 0:
            row.append(self._take())
        elif self._shared(row[-1]):
            old = row[-1]
            new = self._take()
            self.slots[new][:] = self.slots[old]
            self._drop(old)
            row[-1] = new
            self.copies += 1
        self.slots[row[-1]][offset] = token
        self.length[s] += 1

    def free_sequence(self, s):
        for p in self.table.pop(s):
            self._drop(p)
        del self.length[s]

    def read(self, s):
        row = self.table[s]
        return [self.slots[row[i // self.B]][i % self.B]
                for i in range(self.length[s])]


def audit(pool, shadow):
    """Reconstruct the entire pool from logical streams and table entries."""
    if pool.table.keys() != shadow.keys() or pool.length.keys() != shadow.keys():
        raise Violation("active set")
    if len(pool.slots) != pool.M:
        raise Violation("pool size")
    if len(set(map(id, pool.slots))) != pool.M:
        raise Violation("physical buffer alias")
    if len(set(map(id, pool.table.values()))) != len(shadow):
        raise Violation("shared mutable table")
    counts = [0] * pool.M
    for s, tokens in shadow.items():
        row = pool.table[s]
        if pool.length[s] != len(tokens):
            raise Violation("sequence length")
        if len(row) != len(range(0, len(tokens), pool.B)):
            raise Violation("table length")
        if len(set(row)) != len(row):
            raise Violation("intra-sequence alias")
        for j, p in enumerate(row):
            if type(p) is not int or not 0 <= p < pool.M:
                raise Violation("dangling entry")
            counts[p] += 1
            chunk = tokens[j * pool.B:(j + 1) * pool.B]
            if pool.slots[p][:len(chunk)] != chunk:
                raise Violation("token corruption")
            if pool.slots[p][len(chunk):] != [None] * (pool.B - len(chunk)):
                raise Violation("dirty padding")
    if counts != pool.ref or any(type(n) is not int for n in pool.ref):
        raise Violation("reference counts")
    unused = {p for p, n in enumerate(counts) if n == 0}
    if (unused != pool.free or any(type(p) is not int for p in pool.free)
            or len(pool.free) + sum(n > 0 for n in counts) != pool.M):
        raise Violation("free partition")
    if any(pool.slots[p] != [None] * pool.B for p in unused):
        raise Violation("stale free block")


class Replay:
    """Predict token streams and minimum-free allocations before each event."""

    def __init__(self, size, blocks, stats):
        self.pool = Pool(size, blocks)
        self.shadow = {}
        self.rows = {}
        self.stats = stats
        self.copies = 0

    def event(self, op, s, arg=None):
        pool = self.pool
        available = sorted(set(range(pool.M)).difference(*self.rows.values()))
        demand = 0
        copy = False
        if op == "alloc_prompt":
            demand = (len(arg) + pool.B - 1) // pool.B
        elif op == "append_token":
            aligned = len(self.shadow[s]) % pool.B == 0
            if not aligned:
                p = self.rows[s][-1]
                copy = any(t != s and p in row for t, row in self.rows.items())
            demand = int(aligned or copy)
        fits = demand <= len(available)
        try:
            if op == "free_sequence":
                pool.free_sequence(s)
            else:
                getattr(pool, op)(s, arg)
        except OOM:
            if fits:
                raise Violation("spurious OOM") from None
            self.stats["atomic_oom"] += 1
        else:
            if not fits:
                raise Violation("capacity exceeded")
            if op == "alloc_prompt":
                self.shadow[s] = list(arg)
                self.rows[s] = available[:demand]
            elif op == "fork_sequence":
                self.shadow[arg] = self.shadow[s].copy()
                self.rows[arg] = self.rows[s].copy()
            elif op == "append_token":
                self.shadow[s].append(arg)
                if copy:
                    self.rows[s][-1] = available[0]
                    self.copies += 1
                    self.stats["cow_copies"] += 1
                elif demand:
                    self.rows[s].append(available[0])
            else:
                del self.shadow[s], self.rows[s]
        # An OOM leaves the oracle unchanged. Verify the same complete state.
        audit(pool, self.shadow)
        if pool.table != self.rows or pool.copies != self.copies:
            raise Violation("unexpected allocation or copy")
        self.stats["allocator_events"] += 1

    def drain(self):
        for s in list(self.shadow):
            self.event("free_sequence", s)


def datasets():
    sizes = (4, 8, 16, 32)
    return {
        "traces.jsonl": [
            {"B": b, "M": 2 + i % 9, "seed": 512 * j + i + 1, "steps": 40}
            for j, b in enumerate(sizes) for i in range(512)
        ],
        "beams.jsonl": [
            {"B": b, "branches": k, "prompt": p, "generate": g}
            for b in sizes for k in (1, 2, 4, 8)
            for p in (*range(b + 2), 2 * b - 1, 2 * b, 2 * b + 1)
            for g in (0, 1, b + 1)
        ],
    }


def _trace(case, stats):
    b, m, state = case["B"], case["M"], case["seed"]

    def draw(n):
        nonlocal state
        state = (1664525 * state + 1013904223) % (1 << 32)
        return (state * n) >> 32

    replay = Replay(b, m, stats)
    event = replay.event
    # Fork twice with one block left. A successful copy forces the next
    # sibling to stall until the first branch is evicted.
    event("alloc_prompt", 0, range((m - 2) * b + 1 + draw(b - 1)))
    event("fork_sequence", 0, 1)
    event("fork_sequence", 0, 2)
    event("append_token", 1, -1)
    event("append_token", 2, -2)
    event("free_sequence", 1)
    event("append_token", 2, -2)
    for step in range(case["steps"]):
        ids = list(replay.shadow)
        s = ids[draw(len(ids))] if ids else None
        child = next(i for i in range(len(ids) + 1) if i not in replay.shadow)
        action = draw(10)
        if not ids or (action < 2 and len(ids) < 7):
            length = (0, 1, b - 1, b, b + 1, 2 * b, draw(m * b + 2))[draw(7)]
            start = (step + 1) * 1024
            event("alloc_prompt", child, range(start, start + length))
        elif action < 4 and len(ids) < 7:
            event("fork_sequence", s, child)
        elif action < 8:
            event("append_token", s, -3 - step)
        else:
            event("free_sequence", s)
    replay.drain()


def _beam(case, stats):
    b, k = case["B"], case["branches"]
    p, g = case["prompt"], case["generate"]
    per_branch = (p + g + b - 1) // b
    unshared = k * per_branch
    shared = p // b if g else per_branch
    expected = shared + k * (per_branch - shared)

    # Materialise both layouts, each with exactly its predicted capacity.
    private = Replay(b, unshared, stats)
    beams = Replay(b, expected, stats)
    beams.event("alloc_prompt", 0, range(p))
    for s in range(1, k):
        beams.event("fork_sequence", 0, s)
    for i in range(g):
        for s in range(k):
            beams.event("append_token", s, -(s * g + i + 1))
    for s in range(k):
        start = -1 - s * g
        tokens = list(range(p)) + list(range(start, start - g, -1))
        private.event("alloc_prompt", s, tokens)
    if beams.shadow != private.shadow:
        raise Violation("beam outputs")
    private_used = sum(n > 0 for n in private.pool.ref)
    beams_used = sum(n > 0 for n in beams.pool.ref)
    if private_used != unshared or beams_used != expected:
        raise Violation("beam memory")
    if private_used - beams_used != (k - 1) * shared:
        raise Violation("beam savings")
    if beams.pool.copies != (k - 1 if g and p % b else 0):
        raise Violation("beam copy count")
    beams.drain()
    private.drain()


class _Unchecked(Pool):
    def _shared(self, p):
        return False


def _detect(reason, operation, *args):
    try:
        operation(*args)
    except Violation as exc:
        if str(exc) == reason:
            return
        raise
    raise Violation(f"missed fault in {reason}")


def _mutations():
    bad = _Unchecked(4, 2)
    bad.alloc_prompt(0, [11, 12])
    bad.fork_sequence(0, 1)
    bad.append_token(0, 13)
    _detect("dirty padding", audit, bad, {0: [11, 12, 13], 1: [11, 12]})
    bad.append_token(1, 14)
    if bad.read(0) != [11, 12, 14]:
        raise Violation("missing overwrite")
    _detect("token corruption", audit, bad, {0: [11, 12, 13], 1: [11, 12, 14]})

    faults = [
        ("active set", lambda a: a.table.pop(1)),
        ("pool size", lambda a: a.slots.pop()),
        ("physical buffer alias", lambda a: a.slots.__setitem__(1, a.slots[0])),
        ("shared mutable table", lambda a: a.table.update({1: a.table[0]})),
        ("sequence length", lambda a: a.length.update({1: 4})),
        ("table length", lambda a: a.table[0].pop()),
        ("intra-sequence alias", lambda a: a.table.update({0: [0, 0]})),
        ("dangling entry", lambda a: a.table.update({0: [0, -1]})),
        ("dangling entry", lambda a: a.table.update({0: [0, 3]})),
        ("token corruption", lambda a: a.slots[0].reverse()),
        ("reference counts", lambda a: a.ref.pop()),
        ("reference counts", lambda a: a.ref.reverse()),
        ("reference counts", lambda a: a.ref.__setitem__(2, False)),
        ("free partition", lambda a: a.free.clear()),
        ("free partition", lambda a: a.free.add(0)),
        ("stale free block", lambda a: a.slots[2].append(1)),
    ]
    for reason, corrupt in faults:
        pool = Pool(4, 3)
        shadow = {0: list(range(5)), 1: list(range(5))}
        pool.alloc_prompt(0, shadow[0])
        pool.fork_sequence(0, 1)
        audit(pool, shadow)
        corrupt(pool)
        _detect(reason, audit, pool, shadow)

    # Copying an exclusive tail can preserve every visible token and reference
    # count invariant. Only the independent transition prediction rejects it.
    redundant = Replay(4, 2, {"allocator_events": 0})
    redundant.event("alloc_prompt", 0, [7])
    redundant.pool._shared = lambda p: True
    _detect("unexpected allocation or copy", redundant.event, "append_token", 0, 8)

    # Simulate an allocator that consumes a block before discovering OOM.
    leaky = Replay(4, 1, {"atomic_oom": 0})

    def partial_alloc(s, tokens):
        leaky.pool._take()
        raise OOM

    leaky.pool.alloc_prompt = partial_alloc
    _detect("reference counts", leaky.event, "alloc_prompt", 0, range(5))

    pool = Pool(4, 1)
    pool.alloc_prompt(0, [7])
    pool.free_sequence(0)
    _detect("double free", pool._drop, 0)
    try:
        pool.free_sequence(0)
    except KeyError:
        audit(pool, {})
    else:
        raise Violation("unreported double free")
    return len(faults) + 6


def verify(data):
    stats = {"allocator_events": 0, "atomic_oom": 0, "cow_copies": 0,
             "traces": len(data["traces.jsonl"]), "beams": len(data["beams.jsonl"])}
    for case in data["traces.jsonl"]:
        _trace(case, stats)
    for case in data["beams.jsonl"]:
        _beam(case, stats)
    stats["allocator_mutations"] = _mutations()
    return stats
