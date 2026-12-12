"""Exact two-layer causal attention on a rooted token tree.

Depth is the position within a branch. At each layer q = v = h, k = h + depth.
The positive kernel 1 + q*k keeps normalization rational. Each output adds the
normalized attention value to the incoming h. Initial h is token_id + 1.
"""

from fractions import Fraction
from typing import NamedTuple, Sequence


class Slot(NamedTuple):
    """Both layers of the KV cache for a single token."""

    k0: Fraction
    v0: Fraction
    k1: Fraction
    v1: Fraction


def _integers(values, name):
    if type(values) not in (list, tuple) or not values or any(type(x) is not int for x in values):
        raise ValueError(f"{name} must be a nonempty list or tuple of integers")


def _validate_parents(parents):
    _integers(parents, "parents")
    if parents[0] != -1 or any(not 0 <= p < i for i, p in enumerate(parents[1:], 1)):
        raise ValueError("expected root -1 followed by strictly earlier parents")


def _validate_tokens(tokens):
    _integers(tokens, "tokens")
    if any(x < 0 for x in tokens):
        raise ValueError("negative token id")


def ancestor_masks(parents: Sequence[int]) -> list[int]:
    """Return the inclusive ancestry of each node, with root at bit zero."""
    _validate_parents(parents)
    rows = [1]
    for i, parent in enumerate(parents[1:], 1):
        rows.append(rows[parent] | (1 << i))
    return rows


def _indices(mask):
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low


def _attend(query, pairs):
    mass = weighted = Fraction(0)
    for key, value in pairs:
        weight = 1 + query * key
        mass += weight
        weighted += weight * value
    return query + weighted / mass


def _batched(tokens, masks, depths):
    # Materialize every key and value at the same layer before gathering rows.
    def layer(values):
        pairs = [(v + d, v) for v, d in zip(values, depths)]
        outputs = [_attend(q, (pairs[j] for j in _indices(bits)))
                   for q, bits in zip(values, masks)]
        return pairs, outputs

    first, hidden = layer([Fraction(t + 1) for t in tokens])
    second, outputs = layer(hidden)
    slots = tuple(Slot(*a, *b) for a, b in zip(first, second))
    return slots, tuple(outputs)


def tree_decode(parents: Sequence[int], tokens: Sequence[int], masks: Sequence[int]):
    """Validate supplied rows and return cache slots and outputs in tree order."""
    _validate_tokens(tokens)
    _integers(masks, "masks")
    expected = ancestor_masks(parents)
    if len(tokens) != len(parents) or list(masks) != expected:
        raise ValueError("token count or inclusive ancestry mismatch")
    return _batched(tokens, masks, [m.bit_count() - 1 for m in masks])


def _sequential_step(cache, token):
    """Evaluate one autoregressive step via moments of the entire prefix."""
    depth = len(cache)

    def read(value, offset):
        # Include the new position before adding the previously cached pairs.
        key = value + depth
        sum_k, sum_v, sum_kv = key, value, key * value
        for prior in cache:
            k, v = prior[offset], prior[offset + 1]
            sum_k += k
            sum_v += v
            sum_kv += k * v
        numerator = sum_v + value * sum_kv
        denominator = depth + 1 + value * sum_k
        return value + numerator / denominator

    x = Fraction(token + 1)
    y = read(x, 0)
    return Slot(x + depth, x, y + depth, y), read(y, 2)


def sequential_decode(tokens: Sequence[int]):
    """Decode one path from an empty cache, without tree positions or masks."""
    _validate_tokens(tokens)
    slots, outputs = [], []
    for token in tokens:
        slot, value = _sequential_step(slots, token)
        slots.append(slot)
        outputs.append(value)
    return tuple(slots), tuple(outputs)


def rollback(parents: Sequence[int], slots: Sequence[Slot], keep: int):
    """Compact an ancestor-closed set of slots and remap its parent indices.

    Passing one inclusive mask yields a contiguous prefix in decode order.
    Passing a union of masks preserves multiple live branches.
    """
    _validate_parents(parents)
    if (type(slots) not in (list, tuple) or len(slots) != len(parents)
            or any(type(s) is not Slot for s in slots)):
        raise ValueError("expected one cache slot per node")
    if type(keep) is not int or keep <= 0 or keep.bit_length() > len(slots):
        raise ValueError("invalid retained indices")
    remap = {-1: -1}
    compact, new_parents = [], []
    for node in _indices(keep):
        parent = parents[node]
        if parent not in remap:
            raise ValueError("retained node is missing an ancestor")
        remap[node] = len(compact)
        new_parents.append(remap[parent])
        compact.append(slots[node])
    return new_parents, tuple(compact)


def _resume(slots, token, depth):
    """Use the physical prefix for one more query, with an explicit position."""
    x = Fraction(token + 1)
    first = (x + depth, x)
    y = _attend(x, [(s.k0, s.v0) for s in slots] + [first])
    second = (y + depth, y)
    score = _attend(y, [(s.k1, s.v1) for s in slots] + [second])
    return Slot(*first, *second), score


def certify(parents: Sequence[int], tokens: Sequence[int], masks: Sequence[int]) -> dict:
    """Check every leaf path and every prefix, then return exact JSON claims."""
    slots, outputs = tree_decode(parents, tokens, masks)
    internal = set(parents)
    leaves = [i for i in range(len(tokens)) if i not in internal]
    continuations = [None] * len(tokens)
    for leaf in leaves:
        path = []
        node = leaf
        while node != -1:
            path.append(node)
            node = parents[node]
        path.reverse()
        fresh, scores = sequential_decode([tokens[i] for i in path])
        for depth, node in enumerate(path):
            if slots[node] != fresh[depth] or outputs[node] != scores[depth]:
                raise ArithmeticError("masked attention differs from sequential decoding")
            if continuations[node] is not None:
                continue  # Shared prefixes need only one rollback check.
            indices, prefix = rollback(parents, slots, masks[node])
            expected = fresh[:depth + 1]
            if indices != list(range(-1, depth)) or prefix != expected:
                raise ArithmeticError("compacted cache differs from fresh prefix")
            step = _resume(prefix, 0, len(prefix))
            if step != _sequential_step(expected, 0):
                raise ArithmeticError("continuation after rollback differs")
            continuations[node] = str(step[1])

    return {
        "outputs": [str(x) for x in outputs],
        "continuations": continuations,
        "kv": [[str(v) for v in slot] for slot in slots],
        "leaves": leaves,
    }


def stale_witness() -> dict:
    """Expose sibling 1 during masking or after committing branch 0 -> 2."""
    parents, tokens = [-1, 0, 0], [0, 1, 0]
    masks = ancestor_masks(parents)
    slots, scores = tree_decode(parents, tokens, masks)
    # Keep positions fixed in both experiments to isolate sibling contamination.
    _, leaked = _batched(tokens, [1, 3, 7], [0, 1, 1])
    _, prefix = rollback(parents, slots, masks[2])
    _, clean = _resume(prefix, 0, 2)
    _, stale = _resume(slots, 0, 2)
    if clean == stale or leaked[2] == scores[2]:
        raise ArithmeticError("sibling contamination witness failed")
    return {"clean": str(clean), "stale": str(stale),
            "masked": str(scores[2]), "unmasked": str(leaked[2])}
