"""Small counterexamples. All invalid writes occur in detached test models."""

if __name__ == "__main__":
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from pool import Pool, PoolError
from traces import require


def _attention(payload):
    # One query q=1, one scalar head. Each byte packs a key and a signed value.
    return sum((pair >> 4) * ((pair & 15) - 16 * bool(pair & 8)) for pair in payload)


def _rejected(pool):
    try:
        pool.check()
    except PoolError as exc:
        return str(exc)
    raise ValueError("invalid pool went undetected")


def missing_copy():
    pool = Pool(2, 4)
    pool.step("ALLOC", "owner", [0x11, 0x12, 0x13])
    pool.step("SHARE_PREFIX", "owner", "guest", 2)
    p, = pool.tables["owner"]
    before = pool.read("owner")
    require(pool.refs[p] == 2, "ill-formed sharing witness")
    # A short view appends *inside* the longer view's visible prefix.
    bad = pool._clone()
    bad.pages[p][2] = 0x19
    broken = bad.read("owner")
    pool.step("APPEND_COW", "guest", 0x19)
    require(pool.read("owner") == before and pool.read("guest") == broken,
            "correct copy did not isolate writes")
    require(_attention(before) > 0 > _attention(broken), "attention did not flip")
    return {"name": "in_place_append", "refs_before": bad.refs[p],
            "owner": before.hex(), "overwritten": broken.hex(),
            "scores_before_after": [_attention(before), _attention(broken)],
            "protected": pool.read("owner").hex(), "rejection": _rejected(bad)}


def premature_eviction():
    pool = Pool(1, 4)
    pool.step("ALLOC", "reader", [0x11, 0x12])
    saved = pool.snapshot()
    try:
        pool.step("EVICT_LRU_ZERO_REF")
    except PoolError:
        require(pool.snapshot() == saved, "rejected eviction changed the pool")
    else:
        raise ValueError("live eviction succeeded")
    # Interleave a read with erroneous reclamation and reuse of its page ID.
    page, = pool.tables["reader"]
    before = pool.read("reader")
    pool.used.remove(page)
    pool.free.add(page)
    pool.pages[page][:] = bytes(4)
    pool.chains[page], pool.last[page] = b"", 0
    error = _rejected(pool)
    pool.pages[page][:2] = bytes([0x19, 0x19])
    stale = pool.read("reader")
    require(before != stale, "stale read missed reuse")
    return {"name": "live_eviction", "page": page, "live_refs": pool.refs[page],
            "before": before.hex(), "stale_read": stale.hex(), "rejection": error}


def accounting():
    pool = Pool(2, 4)
    pool.step("ALLOC", "owner", [5])
    leaked, doubled = pool._clone(), pool._clone()
    leaked.free.remove(1)
    # Page 0 returns to the pool, is reused, then a stale release of the
    # same ID incorrectly lists the new tenant's allocation as free.
    doubled.step("FREE_SEQ", "owner")
    stale = doubled.step("EVICT_LRU_ZERO_REF")
    doubled.step("ALLOC", "new", [6])
    require(stale in doubled.tables["new"], "expected reuse of the released page")
    doubled.free.add(stale)
    totals = [len(p.free) + len(p.used) for p in (leaked, doubled)]
    require(totals == [pool.M - 1, pool.M + 1], "accounting witness failed")
    return {"name": "pool_accounting", "M": pool.M,
            "leak": totals[0], "double_release": totals[1],
            "rejections": [_rejected(leaked), _rejected(doubled)]}


def _tag(chain):
    h = 0
    for token in chain:
        h = (31 * h + token) % 256
    return h


def collision():
    # The first two deltas contribute 31*1 + 225 = 256 before truncation.
    a = bytes([17, 18, 19, 20, 21, 22, 23, 24])
    b = bytes([18, 243, 19, 20, 21, 22, 23, 24])
    pool = Pool(4, 4)
    pool.step("ALLOC", "first", a)
    tag_only = {_tag(a): pool.read("first")}
    require(a != b and tag_only[_tag(b)] != b, "no false cache hit")
    require(pool.prefix(b) == [], "nonmatching chain hit the radix index")
    pool.step("ALLOC", "second", b)
    require(set(pool.prefix(a)).isdisjoint(pool.prefix(b))
            and pool.prefix(a) == pool.tables["first"]
            and pool.prefix(b) == pool.tables["second"], "wrong chain reused")
    return {"name": "truncated_tag", "chains": [a.hex(), b.hex()], "tag": _tag(a),
            "false_hit": tag_only[_tag(b)].hex(), "exact_tables": pool.tables}


def witnesses():
    return [missing_copy(), premature_eviction(), accounting(), collision()]
