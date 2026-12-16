"""Exact attention for disjoint, possibly sparse, physical KV layouts.

The rational kernel normalises 1 + (q · k)^2. The softmax certificate cancels
coefficients at each rational exponent without evaluating exp.
"""

from fractions import Fraction
from hashlib import sha256
from itertools import permutations


def datasets() -> dict[str, list[dict]]:
    rows = []

    def add(size, lengths, placement):
        tables = []
        cursor = 0
        for length in lengths:
            count = len(range(0, length, size))
            tables.append(list(placement[cursor:cursor + count]))
            cursor += count
        rows.append(dict(block_size=size, physical_blocks=len(placement),
                         lengths=lengths, tables=tables, sample=len(rows)))

    for size in (4, 8, 16, 32):
        for order in permutations(range(4)):
            add(size, [size + 1, 0, size], order)
            add(size, [3 * size + 1], order)
        # Cover every last-block occupancy with holes, including a full tail.
        for tail in range(1, size + 1):
            order = sorted(range(23), key=lambda p: sha256(
                f"{size}/{tail}/{p}".encode("ascii")).digest())
            add(size, [size * 5 + tail, tail, 2 * size - 1, 1], order)
        add(size, [0, 0], [0])
    return {"attention.jsonl": rows}


def _inputs(row):
    """Distinct rational vectors determined by logical coordinates alone."""
    sequences = []
    for s, length in enumerate(row["lengths"]):
        n = row["sample"] + 7 * s
        query = (Fraction(2 + n % 5, 3), Fraction(-1 - s, 4), Fraction(5, 7))
        tokens = []
        for t in range(length):
            key = (Fraction(t - 3, 5), Fraction(s + 1, 2),
                   Fraction((t * 11 + n) % 17 - 8, 3))
            value = (Fraction(2 * t + 1, s + 2), Fraction((n - t) % 13 - 6, 9))
            tokens.append((key, value))
        sequences.append((query, tokens))
    return sequences


def _dense(query, tokens):
    """Column-wise reference reduction over an uninterrupted sequence."""
    keys, values = zip(*tokens)
    scores = tuple(sum(x * y for x, y in zip(query, key, strict=True))
                   for key in keys)
    weights = [1 + z ** 2 for z in scores]
    total = sum(weights)
    output = tuple(sum(w * v for w, v in zip(weights, column, strict=True)) / total
                   for column in zip(*values, strict=True))
    return scores, output


def _scatter(row, sequences):
    # Place whole slices. Unused slots, including tail padding, stay empty.
    size = row["block_size"]
    slots = [None] * (size * row["physical_blocks"])
    for (_, tokens), table in zip(sequences, row["tables"], strict=True):
        for start, p in zip(range(0, len(tokens), size), table, strict=True):
            chunk = tokens[start:start + size]
            slots[p * size:p * size + len(chunk)] = chunk
    return slots


def _gather(query, length, table, size, slots):
    """Read via the block table and accumulate both coordinates in one pass."""
    scores, tokens, addresses = [], [], []
    mass = left = right = 0
    for t in range(length):
        address = size * table[t // size] + t % size
        token = slots[address]
        if token is None:
            raise ValueError("empty slot")
        addresses.append(address)
        tokens.append(token)
        (x, y, z), (a, b) = token
        dot = x * query[0] + y * query[1] + z * query[2]
        scores.append(dot)
        weight = dot * dot + 1
        mass += weight
        left += a * weight
        right += b * weight
    return addresses, tokens, tuple(scores), (left / mass, right / mass)


def _softmax(logits, expected, scores, actual):
    """Subtract the formal softmax denominators and both numerators.

    Each bucket is the coefficient of exp(scale * z) for a fixed logit z.
    The two orders may disagree. Zero coefficients suffice for all real scales.
    """
    diff = {}
    for z, (_, (x, y)) in zip(logits, expected, strict=True):
        n, a, b = diff.get(z, (0, 0, 0))
        diff[z] = n + 1, a + x, b + y
    for z, (_, (u, v)) in zip(scores, actual, strict=True):
        n, a, b = diff.get(z, (0, 0, 0))
        diff[z] = n - 1, a - u, b - v
    if any(coefficients != (0, 0, 0) for coefficients in diff.values()):
        raise ValueError("softmax coefficients")


def _check(row, sequences, slots):
    size, blocks = row["block_size"], row["physical_blocks"]
    if (type(size) is not int or size < 1 or type(blocks) is not int or blocks < 0
            or len(slots) != blocks * size):
        raise ValueError("pool geometry")
    owners = {}
    for s, (table, length) in enumerate(zip(row["tables"], row["lengths"], strict=True)):
        if type(length) is not int or length < 0 or len(table) != (length + size - 1) // size:
            raise ValueError("table length")
        for b, p in enumerate(table):
            if type(p) is not int or not 0 <= p < blocks:
                raise ValueError("block range")
            if p in owners:
                raise ValueError("block alias")
            owners[p] = (s, b)

    visited = set()
    for s, ((q, expected), table) in enumerate(zip(sequences, row["tables"], strict=True)):
        length = row["lengths"][s]
        if len(expected) != length:
            raise ValueError("sequence length")
        if not length:
            continue  # The empty address map has no normalised output.
        addresses, actual, scores, output = _gather(q, length, table, size, slots)
        for t, address in enumerate(addresses):
            p, offset = divmod(address, size)
            owner, logical = owners[p]
            if (owner, logical * size + offset) != (s, t) or address in visited:
                raise ValueError("address inverse")
            visited.add(address)
        logits, reference = _dense(q, expected)
        if logits != scores:
            raise ValueError("logits")
        if output != reference:
            raise ValueError("output")
        _softmax(logits, expected, scores, actual)
        if actual != expected:
            raise ValueError("token identity")
    if visited != {i for i, token in enumerate(slots) if token is not None}:
        raise ValueError("slot coverage")
    return len(visited)


def _known_answer():
    # The weights 2, 1, 1, 1, 5 put half the mass on the second block.
    query = (Fraction(1, 2), 0, 0)
    tokens = [((-2, 0, 0), (1, 2))] + [((0, 0, 0), (0, 0))] * 3
    tokens.append(((4, 0, 0), (4, -3)))
    expected = ((-1, 0, 0, 0, 2), (Fraction(11, 5), Fraction(-11, 10)))
    if _dense(query, tokens) != expected:
        raise ValueError("known rational result")
    row = dict(block_size=4, physical_blocks=3, lengths=[5], tables=[[2, 0]])
    slots = [tokens[-1]] + [None] * 7 + tokens[:4]
    _check(row, [(query, tokens)], slots)


def _mutations():
    row = dict(block_size=4, physical_blocks=5, lengths=[5, 4],
               tables=[[3, 0], [2]], sample=0)
    sequences = _inputs(row)
    slots = _scatter(row, sequences)
    _check(row, sequences, slots)
    killed = 0

    def reject(reason, changed=row, pool=slots):
        nonlocal killed
        try:
            _check(changed, sequences, pool)
        except ValueError as exc:
            if str(exc) != reason:
                raise
            killed += 1
            return
        raise RuntimeError(f"undetected attention mutation ({reason})")

    for table, reason in (([3, 3], "block alias"), ([2, 0], "block alias"),
                          ([-2, 0], "block range"), ([5, 0], "block range"),
                          ([3], "table length"), ([3, 0, 1], "table length"),
                          ([1, 0], "empty slot")):
        reject(reason, changed=dict(row, tables=[table, [2]]))

    def corrupt(index, token, reason):
        changed = slots.copy()
        changed[index] = token
        reject(reason, pool=changed)

    (x, y, z), (a, b) = slots[12]
    corrupt(12, ((x + 1, y, z), (a, b)), "logits")
    corrupt(12, ((x, y, z), (a, b + 1)), "output")
    # A change perpendicular to q preserves even the scores and output.
    q = sequences[0][0]
    corrupt(12, ((x + q[1], y - q[0], z), (a, b)), "token identity")
    corrupt(0, None, "empty slot")
    corrupt(1, slots[0], "slot coverage")
    corrupt(4, slots[0], "slot coverage")
    swapped = slots.copy()
    swapped[12], swapped[13] = swapped[13], swapped[12]
    reject("logits", pool=swapped)

    # Exercise the symbolic check directly, bypassing earlier validation.
    # Flipping a nonzero logit's sign leaves the squared kernel unchanged.
    q, tokens = sequences[0]
    scores, _ = _dense(q, tokens)
    for fault, values in (
        ((-scores[0], *scores[1:]), tokens),
        (scores, [(tokens[0][0], (a + 1, b))] + tokens[1:]),
    ):
        try:
            _softmax(scores, tokens, fault, values)
        except ValueError as exc:
            if str(exc) != "softmax coefficients":
                raise
            killed += 1
        else:
            raise RuntimeError("missed symbolic softmax mutation")
    return killed


def verify(data: dict[str, list[dict]]) -> dict[str, int]:
    _known_answer()
    rows = data["attention.jsonl"]
    tokens = queries = 0
    for row in rows:
        sequences = _inputs(row)
        tokens += _check(row, sequences, _scatter(row, sequences))
        queries += sum(length > 0 for length in row["lengths"])
    return dict(attention_layouts=len(rows), attention_addresses=tokens,
                attention_logits=tokens, attention_coordinates=queries * 2,
                softmax_queries=queries, attention_mutations=_mutations())
