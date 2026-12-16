"""Check chunk records by replaying token and memory traffic from the inputs."""

from fractions import Fraction


def _integers(values, length):
    return (type(values) is list and len(values) == length
            and all(type(x) is int for x in values))


def _match(row, key, expected):
    actual = row[key]
    if type(actual) is not type(expected) or actual != expected:
        raise ValueError(f"incorrect {key}")
    # Equality alone admits booleans and integral floats in integer vectors.
    if type(expected) is list and any(type(x) is not type(y)
                                      for x, y in zip(actual, expected)):
        raise ValueError(f"incorrect type in {key}")


_FIELDS = set("""
    p b d cap bw hardware sizes prefixes linear kv pairs weight_saved
    flops_per_token prompt_flops joint_flops weight_read
    i_dec i_piggy ridge at_ridge times compute_limited
""".split())


def verify_account(row):
    """Verify one prompt with persistent decoders and prompt-only KV charges."""
    if type(row) is not dict or row.keys() != _FIELDS:
        raise ValueError("unexpected accounting fields")
    p, b, d, cap = (row[key] for key in ("p", "b", "d", "cap"))
    if (any(type(x) is not int for x in (p, b, d, cap))
            or not (1 <= b <= p <= 4096 and 1 <= d <= 256 and cap >= b + d)):
        raise ValueError("invalid token budget")
    if not _integers(row["hardware"], 4) or min(row["hardware"]) <= 0:
        raise ValueError("invalid hardware")
    rate, weights, kv_size, bandwidth = row["hardware"]
    if type(row["bw"]) is not str:
        raise ValueError("expected rational string")
    try:
        bw = Fraction(row["bw"])
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError("invalid bytes per unit of work") from exc
    if bw <= 0 or str(bw) != row["bw"]:
        raise ValueError("expected positive canonical rational")

    unit = row['flops_per_token']
    if type(unit) is not int or unit <= 0 or unit * bw != weights:
        raise ValueError("inconsistent work per token")
    sizes, prefixes, intensities = [], [], []
    at_ridge, times, compute_limited = [], [], []
    linear = kv = pairs = weight_saved = 0
    while linear < p:
        size = min(b, p - linear)
        tokens = d + size
        sizes.append(size)
        prefixes.append(linear)
        kv += linear
        pairs += linear * size
        weight_saved += weights
        intensities.append(str(Fraction(tokens * unit, weights)))
        compute = Fraction(tokens, rate)
        memory = Fraction(weights + linear * kv_size, bandwidth)
        at_ridge.append(int(compute >= Fraction(weights, bandwidth)))
        times.append(str(max(compute, memory)))
        compute_limited.append(int(compute >= memory))
        linear += size

    # Every token pair is either within a chunk or crosses a chunk boundary.
    count = (p + b - 1) // b
    if len(sizes) != count or linear != p or 2 * kv != b * count * (count - 1):
        raise ValueError("chunk conservation failed")
    if 2 * pairs + sum(size * size for size in sizes) != p * p:
        raise ValueError("cross-chunk attention identity failed")
    if p % b == 0 and (2 * kv != p * (count - 1) or pairs != b * kv):
        raise ValueError("equal-chunk identity failed")
    if count == 1 and (kv or pairs):
        raise ValueError("unchunked prompt has prefix traffic")

    _match(row, "sizes", sizes)
    _match(row, "prefixes", prefixes)
    _match(row, "linear", linear)
    _match(row, "kv", kv)
    _match(row, "pairs", pairs)
    _match(row, "prompt_flops", sum(n*unit for n in sizes))
    _match(row, "joint_flops", sum((n+d)*unit for n in sizes))
    _match(row, "weight_read", count*weights)
    _match(row, "weight_saved", weight_saved)
    _match(row, "i_dec", str(Fraction(d*unit, weights)))
    _match(row, "i_piggy", intensities)
    _match(row, "ridge", 1 + (weights * rate - 1) // bandwidth)
    _match(row, "at_ridge", at_ridge)
    _match(row, "times", times)
    _match(row, "compute_limited", compute_limited)


def verify_native(rows):
    """Verify complete, contiguous budget sweeps and their joint SLO verdicts."""
    if type(rows) is not list or not rows:
        raise ValueError("empty or invalid native grid")
    for index, row in enumerate(rows):
        if not _integers(row, 16):
            raise ValueError(f"expected 16 integers in native row {index}")

    seen = set()
    start = 0
    while start < len(rows):
        key = tuple(rows[start][:7])
        p, d, a, w, k, ttft_cap, itl_cap = key
        if not (1 <= p <= 256 and 1 <= d <= 128
                and all(1 <= x <= 65536 for x in (a, w, k))
                and all(0 <= x <= 2**40 for x in (ttft_cap, itl_cap))):
            raise ValueError(f"out-of-range workload at native row {start}")
        stop = start + p
        if key in seen or stop > len(rows):
            raise ValueError(f"duplicate or truncated workload at native row {start}")
        seen.add(key)

        feasible = False
        for index in range(start, stop):
            row = rows[index]
            budget = index - start + 1
            if tuple(row[:7]) != key or row[7] != budget:
                raise ValueError(f"out-of-order native row {index}")
            linear = kv = ttft = worst = 0
            for prefix in range(0, p, budget):
                size = min(p - prefix, budget)
                ticks = max((d + size) * a, w + prefix * k)
                linear += size
                kv += prefix
                ttft += ticks
                worst = max(worst, ticks)
            first = int(ttft <= ttft_cap)
            gap = int(worst <= itl_cap)
            joint = first * gap
            if row[8:15] != [linear, kv, ttft, worst, first, gap, joint]:
                raise ValueError(f"incorrect metrics in native row {index}")
            feasible |= bool(joint)

        if any(rows[i][15] != int(not feasible) for i in range(start, stop)):
            raise ValueError(f"incorrect infeasibility at native row {start}")
        start = stop
