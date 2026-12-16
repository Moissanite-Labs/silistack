"""Exhaustive reachability for a finite instance of the checked pool."""

from collections import deque

if __name__ == "__main__":
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from pool import Pool, PoolError
from traces import Exhausted, predict


_NAMES = ("a", "b")
_TOKEN = 1


def _events(pool):
    """Enumerate every well-formed call over this alphabet up to capacity."""
    yield ("EVICT_LRU_ZERO_REF",)
    for name in _NAMES:
        if name in pool.tokens:
            yield ("FREE_SEQ", name)
            yield ("APPEND_COW", name, _TOKEN)
            continue
        for length in range(pool.M * pool.B + 1):
            yield ("ALLOC", name, bytes([_TOKEN]) * length)
        for src in pool.tokens:
            yield ("FORK_BEAM", src, name)
            for n in range(len(pool.tokens[src]) + 1):
                yield ("SHARE_PREFIX", src, name, n)


def _key(pool):
    """Quotient by clock order. Only order and ties affect the next victim.

    Positive stamps always precede the next tick. Zero stays reserved for
    free pages. In a checked state the chains determine the radix terminals,
    and the tables determine every reference count.
    """
    rank = {stamp: i for i, stamp in enumerate(sorted({0, *pool.last}))}
    return (
        tuple(rank[t] for t in pool.last), tuple(pool.chains),
        tuple(map(bytes, pool.pages)),
        tuple((name, pool.tokens[name], tuple(pool.tables[name]))
              for name in sorted(pool.tables)),
    )


def explore():
    """Compare concrete successors to the flat relation until closure."""
    initial = Pool(2, 4)
    pending = deque([initial])
    seen = {_key(initial)}
    transitions = rejections = copies = evictions = 0
    while pending:
        parent = pending.popleft()
        before = parent.snapshot()
        for event in _events(parent):
            child = parent._clone()
            try:
                expected, victim, copied = predict(before, event)
            except Exhausted:
                try:
                    child.step(*event)
                except PoolError:
                    if child.snapshot() != before:
                        raise ValueError(f"partial update on rejection of {event}")
                    rejections += 1
                    continue
                raise ValueError(f"unexpected success for {event}")
            result = child.step(*event)
            if result != victim or child.snapshot() != expected:
                raise ValueError(f"wrong successor for {event} from {before}")
            transitions += 1
            copies += int(copied is not None)
            evictions += int(victim is not None)
            key = _key(child)
            if key not in seen:
                seen.add(key)
                pending.append(child)
    return {
        "M": initial.M, "B": initial.B, "names": len(_NAMES), "token": _TOKEN,
        "states": len(seen), "transitions": transitions, "rejections": rejections,
        "copies": copies, "evictions": evictions,
    }


if __name__ == "__main__":
    import json
    print(json.dumps(explore(), sort_keys=True))
