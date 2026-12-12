"""Single-site changes to attention arithmetic, traversal and cache state."""


def edits():
    # Mask construction, indexing and position.
    yield "rows = [1]", "rows = [0]"
    yield "rows[parent] |", "rows[i - 1] |"
    yield "rows[parent] | (1 << i)", "rows[parent] | (1 << (i - 1))"
    yield "yield low.bit_length() - 1", "yield low.bit_length() - 2"
    yield "m.bit_count() - 1", "m.bit_count()"

    # Kernel weights, normalization and batched projections.
    yield "weight = 1 + query * key", "weight = 1 + query + key"
    yield "mass += weight", "mass += 1"
    yield "weighted += weight * value", "weighted += value"
    yield "return query + weighted / mass", "return weighted / mass"
    yield "pairs = [(v + d, v)", "pairs = [(v, v)"
    yield "(pairs[j] for j", "(pairs[0] for j"
    yield "Fraction(t + 1)", "Fraction(t + 2)"
    yield "second, outputs = layer(hidden)", "second, outputs = layer([v for _, v in first])"
    yield "Slot(*a, *b)", "Slot(*b, *a)"

    # Independent sequential path.
    yield "depth = len(cache)", "depth = len(cache) + 1"
    yield "key, value, key * value", "key, value, Fraction(0)"
    yield "for prior in cache:", "for prior in cache[:-1]:"
    yield "prior[offset], prior[offset + 1]", "prior[0], prior[1]"
    yield "sum_kv += k * v", "sum_kv += k + v"
    yield "numerator = sum_v +", "numerator = sum_k +"
    yield "denominator = depth + 1 +", "denominator = depth +"
    yield "read(y, 2)", "read(x, 2)"

    # Cache remapping, continuation and sibling isolation.
    yield "remap[node] = len(compact)", "remap[node] = len(compact) + 1"
    yield "new_parents.append(remap[parent])", "new_parents.append(remap[node])"
    yield "compact.append(slots[node])", "compact.append(slots[len(compact)])"
    yield "first = (x + depth, x)", "first = (x, x)"
    yield "(s.k0, s.v0) for s", "(s.k0, s.v1) for s"
    yield "second = (y + depth, y)", "second = (y + depth, x)"
    yield "(s.k1, s.v1) for s in slots]", "(s.k1, s.v1) for s in slots[:-1]]"
    yield "step = _resume(prefix, 0,", "step = _resume(slots, 0,"
    yield "_resume(slots, 0, 2)", "_resume(slots, 0, len(slots))"
    yield "[1, 3, 7], [0, 1, 1]", "[1, 3, 7], [0, 1, 2]"
