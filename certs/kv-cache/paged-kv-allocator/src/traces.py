"""Independent transition relation and replayable multi-tenant histories."""

from collections import Counter

if __name__ == "__main__":
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from pool import Pool


def require(ok, why):
    if not ok:
        raise ValueError(why)


class Exhausted(ValueError):
    """No fresh page or no eligible victim exists."""


def predict(state, event):
    """Evaluate one well-formed operation as a pure function on a snapshot.

    Use a flat chain map and a fresh count of every reference. No radix
    traversal, reference deltas, or allocator methods are used here.
    """
    op, *args = event
    B, M, now = state["B"], state["M"], state["clock"] + 1
    free = list(reversed(state["free"]))
    pages = list(map(bytes.fromhex, state["pages"]))
    chains = list(map(bytes.fromhex, state["chains"]))
    tokens = {r: bytes.fromhex(x) for r, x in state["tokens"].items()}
    tables = {r: t[:] for r, t in state["tables"].items()}
    prior = Counter(p for table in tables.values() for p in table)
    last = state["last"][:]
    full = {x: i for i, x in enumerate(chains) if x and len(x) % B == 0}
    victim = None
    copied = None

    def fresh():
        if not free:
            raise Exhausted("no free page")
        return free.pop()

    if op == "ALLOC":
        r, data = args
        tokens[r] = seq = bytes(data)
        tables[r] = []
        for start in range(0, len(seq), B):
            chain = seq[:start + B]
            if chain in full:
                p = full[chain]
            else:
                p = fresh()
                pages[p] = chain[start:].ljust(B, b"\x00")
                chains[p] = chain
            tables[r].append(p)
            last[p] = now
    elif op in ("SHARE_PREFIX", "FORK_BEAM"):
        src, r = args[:2]
        n = args[2] if op == "SHARE_PREFIX" else len(tokens[src])
        tokens[r] = tokens[src][:n]
        tables[r] = tables[src][:(n + B - 1) // B]
        for p in tables[r]:
            last[p] = now
    elif op == "APPEND_COW":
        r, value = args
        offset = len(tokens[r]) % B
        tokens[r] += bytes([value])
        old = tables[r].pop() if offset else None
        if old is not None:
            last[old] = now
        if tokens[r] in full:
            target = full[tokens[r]]
        else:
            if old is None:
                target, base = fresh(), bytes(B)
            else:
                base = pages[old]
                if prior[old] > 1 or chains[old] in full:
                    target = fresh()
                    copied = [old, target]
                else:
                    target = old
            pages[target] = base[:offset] + bytes([value]) + base[offset + 1:]
            chains[target] = tokens[r]
        tables[r].append(target)
        last[target] = now
    elif op == "FREE_SEQ":
        r, = args
        del tokens[r]
        for p in tables.pop(r):
            last[p] = now
    elif op == "EVICT_LRU_ZERO_REF":
        eligible = [(last[p], p) for p in state["used"] if not prior[p]]
        if not eligible:
            raise Exhausted("all resident pages are live")
        _, victim = min(eligible)
        free.append(victim)
        chains[victim], pages[victim], last[victim] = b"", bytes(B), 0
    else:
        raise ValueError("unknown operation")

    counts = Counter(p for table in tables.values() for p in table)
    snapshot = {
        "B": B, "M": M, "clock": now, "tables": tables,
        "tokens": {r: seq.hex() for r, seq in tokens.items()},
        "pages": [page.hex() for page in pages],
        "chains": [chain.hex() for chain in chains],
        "last": last, "refs": [counts[p] for p in range(M)],
        "free": sorted(free), "used": sorted(set(range(M)).difference(free)),
        "cache": sorted([x.hex(), i] for i, x in enumerate(chains) if x and len(x) % B == 0),
    }
    return snapshot, victim, copied


def audit_step(pool, event):
    before = pool.snapshot()
    expected, victim, copied = predict(before, event)
    result = pool.step(*event)
    after = pool.snapshot()
    require(result == victim, "wrong eviction result")
    for field in expected:
        require(after[field] == expected[field], f"{event[0]} disagrees on {field}")
    for name, chain in after["tokens"].items():
        require(pool.read(name).hex() == chain, "tenant bytes differ")
    if copied:
        src, dst = copied
        require(dst in before["free"] and after["refs"][dst] == 1, "copy target not fresh")
        require(before["refs"][src] - after["refs"][src] == 1, "wrong source count")
        require(before["pages"][src] == after["pages"][src], "source changed")
    return {"event": event, "evicted": victim, "copy": copied, "state": after}


def scenario(B, seed):
    """Hit a short shared view, canonical remap and a missing parent in the cache."""
    prefix = [(seed * 29 + i) % 128 for i in range(B)]
    tail = [(seed * 13 + i) % 128 for i in range(B)]
    whole = prefix + tail
    other = [255] + whole[1:]
    yield ["ALLOC", "alice", whole[:-1]]
    yield ["FORK_BEAM", "alice", "beam"]
    yield ["SHARE_PREFIX", "alice", "bob", B + 1]
    yield ["APPEND_COW", "bob", 201]
    yield ["APPEND_COW", "alice", tail[-1]]
    yield ["APPEND_COW", "beam", tail[-1]]
    yield ["ALLOC", "carol", whole + [7]]
    yield ["SHARE_PREFIX", "carol", "eve", B - 1]
    yield ["APPEND_COW", "eve", 200]
    yield ["FREE_SEQ", "bob"]
    yield ["EVICT_LRU_ZERO_REF"]
    yield ["ALLOC", "delta", other]
    yield ["FREE_SEQ", "delta"]
    yield ["EVICT_LRU_ZERO_REF"]
    yield ["EVICT_LRU_ZERO_REF"]
    yield ["ALLOC", "echo", other]
    yield ["FREE_SEQ", "echo"]
    yield ["FREE_SEQ", "carol"]
    yield ["FREE_SEQ", "eve"]
    yield ["FREE_SEQ", "beam"]
    yield ["APPEND_COW", "alice", 0]
    yield ["APPEND_COW", "alice", 1]
    yield ["FREE_SEQ", "alice"]
    for _ in range(7):
        yield ["EVICT_LRU_ZERO_REF"]


def replay(B, seed):
    pool = Pool(8, B)
    for event in scenario(B, seed):
        yield audit_step(pool, event)
    require(pool.free == set(range(pool.M)), "trace did not reclaim the pool")
