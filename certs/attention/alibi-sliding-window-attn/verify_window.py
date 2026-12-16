"""Verify sliding-window certificates by tracing cache slots and multiplying path matrices."""

import argparse
from fractions import Fraction
import json
from math import comb
from pathlib import Path
import sys


MAX_LENGTH = 16
MAX_DEPTH = 4
DEFAULT_INPUT = Path(__file__).resolve().parent / "data" / "window.jsonl"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def ring(length, width):
    """Return the keys visible after each write and the final physical slots."""
    slots = [None] * width
    rows = []
    for i in range(length):
        slot = i % width
        old = i - width if i >= width else None
        require(slots[slot] == old, "incorrect eviction")
        slots[slot] = i
        live = sorted(j for j in slots if j is not None)
        require(live == list(range(max(0, i - width + 1), i + 1)), "wrong causal keys")
        require(len(live) == min(i + 1, width), "wrong cache occupancy")
        rows.append(live)
    return rows, slots


def apply_layer(rows, paths):
    """Left-multiply paths by the 0/1 incidence matrix encoded by rows."""
    return [list(map(sum, zip(*(paths[j] for j in live)))) for live in rows]


def coefficient(distance, width, depth):
    """Extract [x^distance] of (1-x^width)^depth / (1-x)^depth."""
    return sum(
        (-1) ** k * comb(depth, k) * comb(distance - k * width + depth - 1, depth - 1)
        for k in range(min(depth, distance // width) + 1)
    )


def check_paths(paths, global_paths, continued, width, depth):
    size = len(paths)
    counts = [coefficient(d, width, depth) for d in range(size)]
    prefix = [sum(counts[:d + 1]) for d in range(size)]
    for i in range(size):
        for j in range(size):
            d = i - j
            actual = paths[i][j]
            require(actual == (counts[d] if d >= 0 else 0), "local path multiplicity")
            require((actual > 0) == (0 <= d <= depth * (width - 1)), "local cone")
            global_count = global_paths[i][j]
            require(global_count == (prefix[d] if d >= 0 else 0), "global path multiplicity")
            require((global_count > 0) == (j <= i), "global support")
            require((continued[i][j] > 0) == (j <= i), "support after another local layer")


def sink_denominators(width):
    """Compare eviction with pinning at the same query, then compare consecutive queries."""
    rows, _ = ring(width + 1, width)
    before, evicted = rows[-2:]
    pinned = [0] + evicted
    require(0 in before and 0 not in evicted, "sink lifetime")

    # Fixed logits in bits. The sink has score 3 and all other scores are 0.
    mass = [8] + [1] * width

    def distribution(live):
        total = sum(mass[j] for j in live)
        prob = {j: Fraction(mass[j], total) for j in live}
        require(sum(prob.values()) == 1, "normalization")
        return total, prob

    z0, p0 = distribution(before)
    z1, p1 = distribution(evicted)
    z2, p2 = distribution(pinned)
    require(z2 - z1 == mass[0] and z2 - z0 == mass[width], "sink or arrival mass")
    require(z0 - z1 == 7, "temporal jump")
    for j in evicted:
        require(p1[j] == p2[j] / (1 - p2[0]) and p1[j] > p2[j], "redistribution")
        if j in p0:
            require(p2[j] < p0[j] < p1[j], "survivor probability")
    # If the incoming and outgoing masses match, the temporal change can vanish.
    require(len(before) == len(evicted), "uniform-mass control")
    return [z0, z1, z2]


def residual_block(x, rows):
    """A scalar attention head with fixed positional queries and keys, plus a skip."""
    out = []
    for i, live in enumerate(rows):
        query = 1 + i % 2
        mass = [1 << (query * (j % 3)) for j in live]
        weighted = sum(a * x[j] for a, j in zip(mass, live))
        out.append(x[i] + Fraction(2, 3) * weighted / sum(mass))
    return out


def check_blindness(width):
    """Track the constant and linear coefficients of the hidden state in a formal delta."""
    length = MAX_DEPTH * (width - 1) + 2
    rows, _ = ring(length, width)
    base = [Fraction(3 - i, 5) for i in range(length)]
    sensitivity = [Fraction(int(i == 0)) for i in range(length)]
    delta = Fraction(-7, 11)
    changed = base.copy()
    changed[0] += delta
    for depth in range(1, MAX_DEPTH + 1):
        # With fixed logits this block is linear. The same block propagates the
        # exact coefficient of any perturbation, independently of its magnitude.
        base = residual_block(base, rows)
        sensitivity = residual_block(sensitivity, rows)
        changed = residual_block(changed, rows)
        boundary = depth * (width - 1)
        for i, slope in enumerate(sensitivity):
            require(changed[i] - base[i] == delta * slope, "perturbation mismatch")
            require(slope > 0 if i <= boundary else slope == 0, "sensitivity support")
        require(changed[boundary] != base[boundary], "missing boundary response")
        require(changed[boundary + 1] == base[boundary + 1], "leak beyond the cone")


def records():
    sinks = {w: sink_denominators(w) for w in range(1, MAX_LENGTH + 1)}
    for size in range(1, MAX_LENGTH + 1):
        causal, _ = ring(size, size)
        full = sum(map(len, causal))
        require(full == size * (size + 1) // 2, "full edge count")
        for width in range(1, size + 1):
            rows, slots = ring(size, width)
            local = sum(map(len, rows))
            peak = max(map(len, rows))
            saved = full - local
            require(local == size * width - width * (width - 1) // 2, "local edge count")
            require(saved == (size - width) * (size - width + 1) // 2, "edge savings")
            paths = [[int(i == j) for j in range(size)] for i in range(size)]
            for depth in range(1, MAX_DEPTH + 1):
                paths = apply_layer(rows, paths)
                global_paths = apply_layer(causal, paths)
                continued = apply_layer(rows, global_paths)
                check_paths(paths, global_paths, continued, width, depth)
                cache = [depth * len(row) + len(all_keys) for row, all_keys in zip(rows, causal)]
                require(max(cache) == depth * width + size, "hybrid cache bound")
                yield {
                    "s": size, "w": width, "layers": depth, "full": full, "local": local,
                    "saved": saved, "peak": peak, "slots": slots,
                    "paths": [row[0] for row in paths],
                    "hybrid": [row[0] for row in global_paths],
                    "kv": str(Fraction(max(cache), depth + 1)),
                    "sink": sinks[width],
                }


def verify(path):
    count = pairs = 0
    with path.open("rb") as stream:
        for row in records():
            count += 1
            pairs += row["s"] ** 2
            # Exact canonical bytes also fix JSON types, key order, uniqueness and LF.
            encoded = json.dumps(row, sort_keys=True, separators=(",", ":")).encode() + b"\n"
            require(stream.readline(len(encoded) + 1) == encoded, f"incorrect row {count}")
        require(stream.read(1) == b"", "unexpected trailing data")
    for width in range(1, MAX_LENGTH + 1):
        check_blindness(width)
    return count, pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=DEFAULT_INPUT)
    try:
        count, pairs = verify(parser.parse_args().path)
    except (ValueError, OSError) as error:
        print(f"REJECT window: {error}", file=sys.stderr)
        return 1
    print(f"PASS window rows={count} local_pairs={pairs} global_pairs={pairs} "
          f"post_global_pairs={pairs} blindness={MAX_DEPTH * MAX_LENGTH} sinks={MAX_LENGTH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
