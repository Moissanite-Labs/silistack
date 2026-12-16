"""Token trie, parent-linked block digests and independent LCP accounting."""

import hashlib
import json
from copy import deepcopy
from fractions import Fraction

WIDTHS = (1, 4, 8, 16, 32)


def token_tree(requests):
    """Count one slot per edge, including edges inside compressed paths."""
    root = {}
    edges = 0
    hits = []
    for tokens in requests:
        node = root
        before = edges
        for token in tokens:
            if token not in node:
                node[token] = {}
                edges += 1
            node = node[token]
        hits.append(len(tokens) - (edges - before))
    return edges, hits


def digest(data):
    return hashlib.sha256(data).digest()


def block_tree(requests, width, fingerprint=digest):
    """Keep exact (parent id, block) identities even within a digest collision."""
    buckets = {}
    count = 0
    hits = []
    for tokens in requests:
        parent = 0
        key = bytes(32)
        matched = 0
        for start in range(0, len(tokens) - width + 1, width):
            block = tuple(tokens[start:start + width])
            key = fingerprint(key + b"".join(t.to_bytes(8, "big") for t in block))
            bucket = buckets.setdefault(key, {})
            identity = parent, block
            if identity in bucket:
                matched += width
            else:
                count += 1
                bucket[identity] = count
            parent = bucket[identity]
        hits.append(matched)
    return count, hits


def certify(requests, **case):
    edges, shared = token_tree(requests)
    total = sum(map(len, requests))
    rows = []
    for width in WIDTHS:
        count, hits = block_tree(requests, width)
        tails = sum(len(x) % width for x in requests)
        rows.append(dict(width=width, blocks=count, hits=hits,
                         waste=[a - b for a, b in zip(shared, hits)],
                         work=count * width + tails,
                         rate=str(Fraction(sum(hits), total)) if total else None))
    return dict(case=case, requests=requests, naive=total, edges=edges, rows=rows)


def cases():
    for length in range(68):
        stem = list(range(length))
        yield dict(kind="pair", length=length), [stem + [100], stem + [101, 102]]
    yield dict(kind="empty"), [[], []]
    yield dict(kind="nested"), [[], [1], [1, 2], [1, 2, 3], [1, 2], [], [2, 3]]
    # Identical second blocks under distinct parents must remain distinct.
    yield dict(kind="diamond"), [[a] * 32 + [99] * 32 + [b] * 9
                                 for b in (0, 1, 0) for a in (7, 8, 9)]
    for turns in (1, 4, 16, 32):
        for delta in (3, 32):
            trunk = list(range(turns * delta))
            chain = [trunk[:i * delta] for i in range(1, turns + 1)]
            yield dict(kind="turns", turns=turns, delta=delta), chain
            fork = [path + [2000 + i] * delta for i, path in enumerate(chain)]
            yield dict(kind="branches", turns=turns, delta=delta), fork
    for length in (1, 31, 64, 129):
        common = list(range(length))
        for volatile in (False, True):
            requests = [[1000 + i] + common if volatile else common + [1000 + i]
                        for i in range(16)]
            yield dict(kind="header", length=length, volatile=volatile), requests


def records():
    for case, requests in cases():
        yield certify(requests, **case)


def lcp(a, b):
    for i, (u, v) in enumerate(zip(a, b)):
        if u != v:
            return i
    return min(len(a), len(b))


def verify(record):
    """Check the certificate without building either tree or using a digest."""
    if type(record) is not dict:
        raise ValueError("tree record")
    paths, case = record.get("requests"), record.get("case")
    if (type(paths) is not list or not paths or any(type(path) is not list for path in paths)
            or any(type(t) is not int or not 0 <= t < 2**64 for path in paths for t in path)):
        raise ValueError("invalid token or empty batch")
    if type(case) is not dict or type(case.get("kind")) is not str:
        raise ValueError("missing case")
    kind = case["kind"]
    fields = {"pair": {"length"}, "header": {"length", "volatile"},
              "turns": {"turns", "delta"}, "branches": {"turns", "delta"},
              "empty": set(), "nested": set(), "diamond": set()}
    if kind not in fields or case.keys() - {"kind"} != fields[kind]:
        raise ValueError("unknown or incomplete case")
    for key in fields[kind]:
        if key == "volatile":
            if type(case[key]) is not bool:
                raise ValueError("volatile flag")
        elif type(case[key]) is not int or case[key] < 0:
            raise ValueError("case dimension")
    total = sum(map(len, paths))
    lengths = [max((lcp(x, y) for y in paths[:i]), default=0)
               for i, x in enumerate(paths)]
    # Sorted neighbours account for every distinct prefix exactly once.
    ordered = sorted(paths)
    edges = total - sum(lcp(x, y) for x, y in zip(ordered, ordered[1:]))
    if edges + sum(lengths) != total:
        raise ValueError("prefix conservation")
    if kind == "header":
        size = case["length"]
        r = len(paths)
        if size == 0 or r < 2 or any(len(x) != size + 1 for x in paths):
            raise ValueError("prompt size")
        volatile = case["volatile"]
        bodies = {tuple(x[1:] if volatile else x[:-1]) for x in paths}
        tags = {x[0] if volatile else x[-1] for x in paths}
        if len(bodies) != 1 or len(tags) != r:
            raise ValueError("prompt or request tag")
        shared = 0 if volatile else size
        if lengths != [0] + [shared] * (r - 1) or edges != r + (r * size if volatile else size):
            raise ValueError("changing first token")
    elif kind in ("turns", "branches"):
        k, d = case["turns"], case["delta"]
        leaf = d if kind == "branches" else 0
        if not d or k != len(paths):
            raise ValueError("turn count or width")
        for i, path in enumerate(paths):
            if (len(path) != (i + 1) * d + leaf or lengths[i] != i * d
                    or path[:(i + 1) * d] != paths[-1][:(i + 1) * d]):
                raise ValueError("trunk or branch")
        if total != k * (k + 1) * d // 2 + k * leaf or edges != k * (d + leaf):
            raise ValueError("cumulative prefill")
    elif kind == "pair" and lengths != [0, case["length"]]:
        raise ValueError("pair length")
    elif kind == "empty" and total:
        raise ValueError("nonempty fixture")
    elif kind == "nested" and lengths != [0, 0, 1, 2, 2, 0, 0]:
        raise ValueError("nesting")
    elif kind == "diamond":
        if (len(paths) != 9 or any(len(x) != 73 or x[32:64] != paths[0][32:64] for x in paths)
                or lengths != [0] * 3 + [64] * 3 + [73] * 3):
            raise ValueError("repeated block under distinct parents")

    expected_rows = []
    for b in WIDTHS:
        hits = [b * (n // b) for n in lengths]
        wasted = [n % b for n in lengths]
        count = sum(len(x) // b for x in paths) - sum(hits) // b
        work = total - sum(hits)
        if work != edges + sum(wasted) or work != b * count + sum(len(x) % b for x in paths):
            raise ValueError("block conservation")
        rate = str(Fraction(total - work, total)) if total else None
        expected_rows.append(dict(width=b, hits=hits, waste=wasted, blocks=count,
                                  work=work, rate=rate))
    expected = dict(case=case, requests=paths, naive=total, edges=edges, rows=expected_rows)
    if json.dumps(expected, sort_keys=True) != json.dumps(record, sort_keys=True):
        raise ValueError("tree certificate")


def mutations():
    sample = certify([[1] * 35 + [2], [1] * 35 + [3]], kind="pair", length=35)
    verify(sample)
    faults = (("naive",), ("edges",), ("requests", 1, 0), ("case", "length"),
              ("rows", 1, "width"), ("rows", 2, "blocks"), ("rows", 3, "hits", 1),
              ("rows", 4, "waste", 1), ("rows", 4, "work"), ("rows", 0, "rate"))
    volatile = certify([[1, 8, 9], [2, 8, 9]], kind="header", volatile=True, length=2)
    verify(volatile)
    injections = [(sample, path) for path in faults]
    injections += [(volatile, ("case", "kind")), (volatile, ("requests", 1, 1))]
    for original, path in injections:
        broken = deepcopy(original)
        target = broken
        for key in path[:-1]:
            target = target[key]
        last = path[-1]
        target[last] = 0 if isinstance(target[last], str) else target[last] + 1
        try:
            verify(broken)
        except ValueError:
            continue
        raise RuntimeError(f"surviving tree mutation {path}")
    # Force every block into one bucket. Dropping the parent would share
    # the second and third blocks of unrelated paths.
    for b in WIDTHS:
        paths = [[i] * b + [8, 9] * b for i in (3, 4, 3)]
        if block_tree(paths, b, lambda _: bytes(32)) != (6, [0, 0, 3 * b]):
            raise RuntimeError("collision misidentified a prefix")
    return len(injections)
